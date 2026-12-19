"""GA3B controller configuration and dispatch."""
from robot.control import ControllerBase, _number

YAW_ACTION_SIZE = 5
OPEN_THRESHOLD = 0.5
STALL_TICKS = 5


def full_settings(control):
    full = control.get('full') or {}
    scale = _number(full.get('action_scale_m', control['action_scale_xy_m']), 'full.action_scale_m')
    low = _number(full.get('min_height_m', control['grasp_height_m'] - control['z_tolerance_m']),
                  'full.min_height_m')
    high = _number(full.get('max_height_m', control['transport_height_m'] + 0.04), 'full.max_height_m')
    if not 0 < scale <= 0.02:
        raise ValueError('full.action_scale_m must be in (0, 0.02]')
    if not low < control['grasp_height_m'] <= control['transport_height_m'] < high:
        raise ValueError('full height limits must bracket grasp and transport heights')
    return scale, low, high


class FullController(ControllerBase):

    def __init__(self, config):
        control = dict(config['control'])
        if control.get('policy_mode') != 'full' or control.get('action_size') != YAW_ACTION_SIZE:
            raise ValueError('GA3B requires five policy outputs')
        self.ACTION_SIZE = YAW_ACTION_SIZE
        self.scale, self.min_height, self.max_height = full_settings(control)
        self.yaw_scale = _number((control.get('full') or {}).get('yaw_scale_rad'), 'full.yaw_scale_rad')
        if not 0 < self.yaw_scale <= 0.22:          # 시뮬 max_joint_delta_rad
            raise ValueError('full.yaw_scale_rad must be in (0, 0.22]')
        super().__init__({**config, 'control': control})

    def reset(self):
        super().reset()
        self.previous_action = (0.0,) * self.ACTION_SIZE
        self.open_command = True
        self.z_history = []


def make_controller(config):
    from robot.free_control import FreeController, FREE_VERSION, FREE_SIZE
    obs = config['observation']
    if obs.get('version') != FREE_VERSION or obs.get('size') != FREE_SIZE:
        raise ValueError('GA3B requires g15_free_v2 with 34 observations')
    return FreeController(config)


def build_full_observation(controller, state, config):
    from robot.free_control import build_free_observation
    return build_free_observation(controller, state, config)
