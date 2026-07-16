import os
import ntpath

from lib.test.evaluation.environment import EnvSettings


workspace_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_path = os.environ.get('UMATRACK_DATA_ROOT', '/path/to/datasets')


def _windows_to_wsl_path(path):
    drive, tail = ntpath.splitdrive(path)
    if not drive:
        return path
    return '/mnt/{}/{}'.format(drive[0].lower(), tail.lstrip('\\/').replace('\\', '/'))


def _host_path(path):
    return _windows_to_wsl_path(path) if os.name == 'posix' else path

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.
    dataset_root = _host_path(dataset_path)

    settings.davis_dir = ''
    settings.got10k_lmdb_path = os.path.join(dataset_root, 'lmdb', 'Got10k_lmdb')
    settings.got10k_path = os.path.join(dataset_root, 'got10k')
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.lasot_lmdb_path = os.path.join(dataset_root, 'lmdb', 'lasot_lmdb')
    settings.lasot_path = os.path.join(dataset_root, 'LaSOT')
    settings.network_path = os.path.join(workspace_path, 'test', 'networks')    # Where tracking networks are stored.
    settings.nfs_path = os.path.join(dataset_root, 'nfs')
    settings.otb_path = os.path.join(dataset_root, 'OTB2015')
    settings.prj_dir = workspace_path
    settings.result_plot_path = os.path.join(workspace_path, 'test', 'result_plots')
    settings.results_path = os.path.join(workspace_path, 'test', 'tracking_results')    # Where to store tracking results
    settings.save_dir = workspace_path
    settings.segmentation_path = os.path.join(workspace_path, 'test', 'segmentation_results')
    settings.tc128_path = os.path.join(dataset_root, 'TC128')
    settings.tn_packed_results_path = ''
    settings.tpl_path = ''
    settings.trackingnet_path = os.path.join(dataset_root, 'trackingnet')
    settings.uav_path = os.path.join(dataset_root, 'UAV123')
    settings.vot_path = os.path.join(dataset_root, 'VOT2019')
    settings.youtubevos_dir = ''

    return settings
