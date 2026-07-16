import os
import ntpath
import sys
workspace_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if workspace_path not in sys.path:
    sys.path.append(workspace_path)


def _windows_to_wsl_path(path):
    drive, tail = ntpath.splitdrive(path)
    if not drive:
        return path
    return '/mnt/{}/{}'.format(drive[0].lower(), tail.lstrip('\\/').replace('\\', '/'))


def _host_path(path):
    return _windows_to_wsl_path(path) if os.name == 'posix' else path


dataset_path = os.environ.get('UMATRACK_DATA_ROOT', '/path/to/datasets')


class EnvironmentSettings:
    def __init__(self):
        dataset_root = _host_path(dataset_path)

        self.workspace_dir = workspace_path  # Base directory for saving network checkpoints.
        self.tensorboard_dir = os.path.join(workspace_path, 'tensorboard')    # Directory for tensorboard files.
        self.pretrained_networks = os.path.join(workspace_path, 'pretrained_networks')
        self.lasot_dir = os.path.join(dataset_root, 'LaSOT')
        self.got10k_dir = os.path.join(dataset_root, 'got10k')
        self.lasot_lmdb_dir = os.path.join(dataset_root, 'lmdb', 'lasot_lmdb')
        self.got10k_lmdb_dir = os.path.join(dataset_root, 'lmdb', 'Got10k_lmdb')
        self.trackingnet_dir = os.path.join(dataset_root, 'trackingnet')
        self.trackingnet_lmdb_dir = os.path.join(dataset_root, 'lmdb', 'trackingnet_lmdb')
        self.coco_dir = os.path.join(dataset_root, 'coco')
        self.coco_lmdb_dir = os.path.join(dataset_root, 'lmdb', 'coco_lmdb')
        self.felt_dir = os.path.join(dataset_root, 'felt', 'train')
        self.lvis_dir = ''
        self.sbd_dir = ''
        self.imagenet_dir = os.path.join(dataset_root, 'vid')
        self.imagenet_lmdb_dir = os.path.join(dataset_root, 'lmdb', 'vid_lmdb')
        self.imagenetdet_dir = ''
        self.ecssd_dir = ''
        self.hkuis_dir = ''
        self.msra10k_dir = ''
        self.davis_dir = ''
        self.youtubevos_dir = ''
