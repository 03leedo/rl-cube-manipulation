"""빈 집게 자동 개방은 준비 이동이 있는 실행에서 기본으로 켜진다 (12/18)."""
import sys
from unittest.mock import patch

import pytest

from robot import control


def parsed(*opts):
    with patch.object(sys, 'argv', ['robot.control', *opts]), patch('robot.runner.run') as run:
        control.main()
    return run.call_args.args[0]


@pytest.mark.parametrize('opts', [
    ('--mode', 'policy', '--model', 'm.zip', '--real'),
    ('--mode', 'policy', '--model', 'm.zip', '--from-current', '--real'),
    ('--mode', 'policy', '--model', 'm.zip', '--from-current', '--check-start'),
    ('--mode', 'policy', '--model', 'm.zip', '--prepare-first', '--real'),
    ('--mode', 'ready', '--real'),
])
def test_on_by_default_when_preparing(opts):
    assert parsed(*opts).open_empty_gripper is True


def test_opt_out():
    args = parsed('--mode', 'policy', '--model', 'm.zip', '--from-current', '--real',
                  '--no-open-empty-gripper')
    assert args.open_empty_gripper is False


def test_off_without_a_preparing_move():
    args = parsed('--mode', 'manual', '--grip', 'open', '--real')
    assert args.open_empty_gripper is False


def test_explicit_without_a_preparing_move_is_refused():
    with patch.object(sys, 'argv', ['robot.control', '--mode', 'manual', '--real',
                                    '--open-empty-gripper']), patch('robot.runner.run') as run:
        with pytest.raises(SystemExit):
            control.main()
        run.assert_not_called()
