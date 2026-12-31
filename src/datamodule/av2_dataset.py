from typing import List
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class Av2Dataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split: str = None,
        num_historical_steps: int = 50,
        num_future_steps: int = 60,
        sequence_origins: List[int] = [50],
        radius: float = 150.0,
        train_mode: str = 'only_focal',
        use_raceline: bool = True,
        use_raceline_velocity: bool = False,
        kd_targets: str = None,
    ):
        assert train_mode in ['only_focal', 'focal_and_scored']
        assert split in ['train', 'val', 'test']
        super(Av2Dataset, self).__init__()

        self.data_folder = Path(data_root) / split
        self.file_list = sorted(list(self.data_folder.glob('*.pt')))
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = 0 if split =='test' else num_future_steps
        self.sequence_origins = sequence_origins
        self.mode = 'only_focal' if split != 'train' else train_mode
        self.radius = radius
        self.use_raceline = use_raceline
        self.use_raceline_velocity = use_raceline_velocity

        print(
            f'data root: {data_root}/{split}, total number of files: {len(self.file_list)}'
        )
        # distillation (kd_targets = path prefix of the teacher targets, <prefix>__<split>.npz from
        # data/curation/distillation/kd_targets.py): 6 teacher modes in the scene's agent frame + their probabilities,
        # looked up by scenario id; only for the plain single-origin dataset (the frame of the teachers' inference)
        self.kd = None
        if kd_targets and split != 'test':
            assert list(sequence_origins) == [num_historical_steps], 'kd targets are in the frame of the single origin'
            z = np.load(f'{kd_targets}__{split}.npz')
            self.kd = {'index': {str(n): i for i, n in enumerate(z['names'])},
                       'traj': z['kd_traj'], 'prob': z['kd_prob']}
            print(f'kd targets: {kd_targets}__{split}.npz, {len(z["names"])} scenes')

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, index: int):
        data = torch.load(self.file_list[index])
        data = self.process(data)
        if self.kd is not None:
            d = data[0]
            i = self.kd['index'].get(str(d['scenario_id']), -1)
            d['kd_valid'] = torch.tensor(i >= 0)
            d['kd_traj'] = torch.from_numpy(self.kd['traj'][max(i, 0)].astype(np.float32))
            d['kd_prob'] = torch.from_numpy(self.kd['prob'][max(i, 0)].astype(np.float32))
        return data
    
    def process(self, data):
        sequence_data = []
        train_idx = [data['focal_idx']]
        
        # 'only_focal' for single-agent setting, 'focal_and_scored' for multi-agent setting
        if self.mode == 'focal_and_scored':
            train_idx += data['scored_idx']
        
        for cur_step in self.sequence_origins:
            for ag_idx in train_idx:
                ag_dict = self.process_single_agent(data, ag_idx, cur_step)
            sequence_data.append(ag_dict)
        
        return sequence_data

    @staticmethod
    def get_lane_num_points(data):
        if 'lane_num_points' in data:
            return data['lane_num_points'].long()

        # data preprocessed before 'lane_num_points' was stored: recover the
        # counts from the trailing pad_sequence zeros, which real map points
        # (map coordinates, always well away from the map origin) never are
        real = (data['lane_positions'][..., :2] != 0).any(dim=-1)
        return real.size(1) - real.flip(-1).long().argmax(dim=-1)

    def process_single_agent(self, data, idx, step=50):
        # info for cur_agent on cur_step
        cur_agent_id = data['agent_ids'][idx]
        origin = data['x_positions'][idx, step - 1].double()
        theta = data['x_angles'][idx, step - 1].double()
        rotate_mat = torch.tensor(
            [
                [torch.cos(theta), -torch.sin(theta)],
                [torch.sin(theta), torch.cos(theta)],
            ],
        )
        ag_mask = torch.norm(data['x_positions'][:, step - 1] - origin, dim=-1) < self.radius
        ag_mask = ag_mask * data['x_valid_mask'][:, step - 1]
        ag_mask[idx] = False

        # transform agents to local
        st, ed = step - self.num_historical_steps, step + self.num_future_steps
        attr = torch.cat([data['x_attr'][[idx]], data['x_attr'][ag_mask]])
        pos = data['x_positions'][:, st: ed]
        pos = torch.cat([pos[[idx]], pos[ag_mask]])
        head = data['x_angles'][:, st: ed]
        head = torch.cat([head[[idx]], head[ag_mask]])
        vel = data['x_velocity'][:, st: ed]
        vel = torch.cat([vel[[idx]], vel[ag_mask]])
        valid_mask = data['x_valid_mask'][:, st: ed]
        valid_mask = torch.cat([valid_mask[[idx]], valid_mask[ag_mask]])

        pos[valid_mask] = torch.matmul(pos[valid_mask].double() - origin, rotate_mat).to(torch.float32)
        head[valid_mask] = (head[valid_mask] - theta + np.pi) % (2 * np.pi) - np.pi

        # transform lanes to local
        l_pos = data['lane_positions']
        l_attr = data['lane_attr']
        l_is_int = data['is_intersections']
        l_pos_xy = l_pos[..., :2]
        if self.use_raceline_velocity:
            l_pos_v = l_pos[..., 2:]

        # slots past a segment's real length hold pad_sequence zeros in *map*
        # coordinates, so the transform below turns them into a phantom lane
        # point at the projected map origin. Track them and never use them.
        l_num_pts = self.get_lane_num_points(data)
        l_pad_mask = torch.arange(l_pos.size(1))[None, :] >= l_num_pts[:, None]

        l_pos_xy = torch.matmul(l_pos_xy.reshape(-1, 2).double() - origin, rotate_mat).reshape(-1, l_pos_xy.size(1), 2).to(torch.float32)

        # points 9 and 10 define center and heading, clamped to the real points
        # of short segments (same convention as the C++ feature builder)
        seg_idx = torch.arange(l_pos_xy.size(0))
        idx_a = torch.clamp(l_num_pts - 1, max=9)
        idx_b = torch.clamp(l_num_pts - 1, max=10)
        l_ctr = 0.5 * (l_pos_xy[seg_idx, idx_a] + l_pos_xy[seg_idx, idx_b])
        l_head = torch.atan2(
            l_pos_xy[seg_idx, idx_b, 1] - l_pos_xy[seg_idx, idx_a, 1],
            l_pos_xy[seg_idx, idx_b, 0] - l_pos_xy[seg_idx, idx_a, 0],
        )
        l_valid_mask = (
            (l_pos_xy[:, :, 0] > -self.radius) & (l_pos_xy[:, :, 0] < self.radius)
            & (l_pos_xy[:, :, 1] > -self.radius) & (l_pos_xy[:, :, 1] < self.radius)
            & ~l_pad_mask
        )

        # real, in-window lane points in the local frame, for the outlier filter
        valid_lane_points = l_pos_xy[l_valid_mask]

        if self.use_raceline_velocity:
            l_pos = torch.cat([l_pos_xy, l_pos_v], dim=-1)
        else:
            l_pos = l_pos_xy
        l_mask = l_valid_mask.any(dim=-1)
        l_pos = l_pos[l_mask]
        l_is_int = l_is_int[l_mask]
        l_attr = l_attr[l_mask]
        l_ctr = l_ctr[l_mask]
        l_head = l_head[l_mask]
        l_valid_mask = l_valid_mask[l_mask]

        l_pos = torch.where(
            l_valid_mask[..., None], l_pos, torch.zeros_like(l_pos)
        )

        # remove outliers
        if valid_lane_points.size(0) > 0:
            nearest_dist = torch.cdist(pos[:, self.num_historical_steps - 1, :2],
                                       valid_lane_points).min(dim=1).values
            ag_mask = nearest_dist < 5
        else:
            ag_mask = torch.ones(pos.size(0), dtype=torch.bool)
        ag_mask[0] = True
        pos = pos[ag_mask]
        head = head[ag_mask]
        vel = vel[ag_mask]
        attr = attr[ag_mask]
        valid_mask = valid_mask[ag_mask]

        # post_process
        head = head[:, :self.num_historical_steps]
        vel_future = vel[:, self.num_historical_steps:]
        vel = vel[:, :self.num_historical_steps]
        pos_ctr = pos[:, self.num_historical_steps - 1].clone()
        if self.num_future_steps > 0:
            type_mask = attr[:, [-1]] != 3
            pos, target = pos[:, :self.num_historical_steps], pos[:, self.num_historical_steps:]
            target_mask = type_mask & valid_mask[:, [self.num_historical_steps - 1]] & valid_mask[:, self.num_historical_steps:]
            valid_mask = valid_mask[:, :self.num_historical_steps]
            target = torch.where(
                target_mask.unsqueeze(-1),
                target - pos_ctr.unsqueeze(1), torch.zeros(pos_ctr.size(0), self.num_future_steps, 2),   
            )
        else:
            target = target_mask = None

        diff_mask = valid_mask[:, :self.num_historical_steps - 1] & valid_mask[:, 1: self.num_historical_steps]
        tmp_pos = pos.clone()
        pos_diff = pos[:, 1:self.num_historical_steps] - pos[:, :self.num_historical_steps - 1]
        
        # add target velocity and acceleration 
        target_diff = None
        if target is not None:
            target_diff_tmp = torch.cat((pos[:, -1].unsqueeze(1), target), dim=1)
            target_diff = target_diff_tmp[:, 1:self.num_future_steps+1] - target_diff_tmp[:, :self.num_future_steps]
            target_diff_tmp = target_diff.clone()
            diff_mask_target_tmp = torch.cat((valid_mask[:,-1].unsqueeze(1), target_mask), dim=1)
            diff_mask_target = diff_mask_target_tmp[:, 1:self.num_future_steps + 1] & diff_mask_target_tmp[:, : self.num_future_steps]
            target_diff[:, :] = torch.where(
                diff_mask_target.unsqueeze(-1),
                target_diff_tmp, torch.zeros(target_diff_tmp.size(0), self.num_future_steps, 2)
            )
        
        pos[:, 1:self.num_historical_steps] = torch.where(
            diff_mask.unsqueeze(-1),
            pos_diff, torch.zeros(pos.size(0), self.num_historical_steps - 1, 2)
        )
        pos[:, 0] = torch.zeros(pos.size(0), 2)

        tmp_vel = vel.clone()
        vel_diff = vel[:, 1:self.num_historical_steps] - vel[:, :self.num_historical_steps - 1]
        vel[:, 1:self.num_historical_steps] = torch.where(
            diff_mask,
            vel_diff, torch.zeros(vel.size(0), self.num_historical_steps - 1)
        )
        vel[:, 0] = torch.zeros(vel.size(0))
        
        # add target velocity and acceleration
        if target is not None:
            tmpvel_future = vel_future.clone()
            tmpvel_future = torch.cat((tmp_vel[:, -1].unsqueeze(1), tmpvel_future), dim=1)
            vel_diff_future= tmpvel_future[:, 1:self.num_future_steps+1] - tmpvel_future[:, :self.num_future_steps]
            vel_future[:, :] = torch.where(
                diff_mask_target,
                vel_diff_future, torch.zeros(vel_diff_future.size(0), self.num_future_steps)
            )
        
        return {
            'target': target,
            'target_diff': target_diff,
            'target_vel_diff': vel_future,
            'target_mask': target_mask,

            'x_positions_diff': pos,
            'x_positions': tmp_pos,
            'x_attr': attr,
            'x_centers': pos_ctr,
            'x_angles': head,
            'x_velocity': tmp_vel,
            'x_velocity_diff': vel,
            'x_valid_mask': valid_mask,

            'lane_positions': l_pos,
            'lane_centers': l_ctr,
            'lane_angles': l_head,
            'lane_attr': l_attr,
            'lane_valid_mask': l_valid_mask,
            'is_intersections': l_is_int,
            
            'origin': origin.view(1, 2),
            'theta': theta.view(1),
            'scenario_id': data['scenario_id'],
            'track_id': cur_agent_id,
            'city': data['city'],
            'timestamp': torch.Tensor([step * 0.1])
        }
    

def collate_fn(seq_batch):
    seq_data = []
    for i in range(len(seq_batch[0])):
        batch = [b[i] for b in seq_batch]
        data = {}

        for key in [
            'x_positions_diff',
            'x_attr',
            'x_positions',
            'x_centers',
            'x_angles',
            'x_velocity',
            'x_velocity_diff',
            'lane_positions',
            'lane_centers',
            'lane_angles',
            'lane_attr',
            'is_intersections',
        ]:
            data[key] = pad_sequence([b[key] for b in batch], batch_first=True)

        if 'x_scored' in batch[0]:
            data['x_scored'] = pad_sequence(
                [b['x_scored'] for b in batch], batch_first=True
            )

        if batch[0]['target'] is not None:
            data['target'] = pad_sequence([b['target'] for b in batch], batch_first=True)
            data['target_diff'] = pad_sequence([b['target_diff'] for b in batch], batch_first=True)
            data['target_vel_diff'] = pad_sequence([b['target_vel_diff'] for b in batch], batch_first=True)
            data['target_mask'] = pad_sequence(
                [b['target_mask'] for b in batch], batch_first=True, padding_value=False
            )

        for key in ['x_valid_mask', 'lane_valid_mask']:
            data[key] = pad_sequence(
                [b[key] for b in batch], batch_first=True, padding_value=False
            )

        data['x_key_valid_mask'] = data['x_valid_mask'].any(-1)
        data['lane_key_valid_mask'] = data['lane_valid_mask'].any(-1)

        if 'kd_traj' in batch[0]:
            for key in ['kd_traj', 'kd_prob', 'kd_valid']:
                data[key] = torch.stack([b[key] for b in batch])
        data['scenario_id'] = [b['scenario_id'] for b in batch]
        data['track_id'] = [b['track_id'] for b in batch]

        data['origin'] = torch.cat([b['origin'] for b in batch], dim=0)
        data['theta'] = torch.cat([b['theta'] for b in batch])
        data['timestamp'] = torch.cat([b['timestamp'] for b in batch])
        seq_data.append(data)
    return seq_data
