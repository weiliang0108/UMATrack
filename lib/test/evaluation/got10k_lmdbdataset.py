import numpy as np

from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.utils.lmdb_utils import decode_str, get_lmdb_handle


class GOT10KlmdbDataset(BaseDataset):
    """GOT-10k dataset loaded from an LMDB package."""

    def __init__(self, split):
        super().__init__()
        self.base_path = self.env_settings.got10k_lmdb_path
        self.split = split
        self.sequence_list = self._get_sequence_list(split)

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        sequence_path = '{}/{}'.format(self._lmdb_split(), sequence_name)
        anno_path = '{}/groundtruth.txt'.format(sequence_path)

        gt_str = decode_str(self.base_path, anno_path).strip()
        gt_list = [list(map(float, line.split(','))) for line in gt_str.splitlines()]
        ground_truth_rect = np.array(gt_list).astype(np.float64)

        frames_list = [[self.base_path, frame_key] for frame_key in self._get_frame_keys(sequence_path, ground_truth_rect)]

        return Sequence(sequence_name, frames_list, 'got10k', ground_truth_rect.reshape(-1, 4))

    def __len__(self):
        return len(self.sequence_list)

    def _lmdb_split(self):
        if self.split in ['test', 'val']:
            return self.split
        return 'train'

    def _get_sequence_list(self, split):
        sequence_list = decode_str(self.base_path, '{}/list.txt'.format(self._lmdb_split())).splitlines()

        if split == 'ltrval':
            with open('{}/got10k_val_split.txt'.format(self.env_settings.dataspec_path)) as f:
                seq_ids = f.read().splitlines()

            sequence_list = [sequence_list[int(x)] for x in seq_ids]
        return sequence_list

    def _get_frame_keys(self, sequence_path, ground_truth_rect):
        if self.split != 'test' and ground_truth_rect.shape[0] > 1:
            return ['{}/{:08d}.jpg'.format(sequence_path, frame_number)
                    for frame_number in range(1, ground_truth_rect.shape[0] + 1)]

        handle = get_lmdb_handle(self.base_path)
        frame_keys = []
        frame_number = 1
        while True:
            frame_key = '{}/{:08d}.jpg'.format(sequence_path, frame_number)
            if handle.get(frame_key.encode()) is None:
                break
            frame_keys.append(frame_key)
            frame_number += 1

        if not frame_keys:
            raise FileNotFoundError('No GOT-10k LMDB frames found under {}'.format(sequence_path))
        return frame_keys
