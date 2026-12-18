import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import yaml


PACKAGE = Path(__file__).resolve().parents[1]
XACRO = PACKAGE / "urdf" / "elbo.urdf.xacro"
ARM = [f"joint_{index}" for index in range(1, 7)]
ACTUATED = [*ARM, "gripper"]
LIMITS = {
    "joint_1": (-1.5509, 1.5509),
    "joint_2": (-1.5707, 1.6122),
    "joint_3": (-1.7533, 1.6057),
    "joint_4": (-2.62, 3.252),
    "joint_5": (-1.3775, 1.7641),
    "joint_6": (-3.2014, 2.7336),
    "gripper": (0.0, 2.2028),
}
LINKS = {
    "base_link", "base", "turret", "upper_arm", "forearm", "roll_link", "wrist", "gripper_carriage",
    "gripper_pinion", "jaw_a", "jaw_b", "gripper_frame_link", "tool0", "camera_link", "camera_optical_frame",
}


def _xacro(*args):
    return subprocess.run(["xacro", str(XACRO), *args], check=True, capture_output=True, text=True).stdout


def _rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _floats(element, key, default="0 0 0"):
    return np.array([float(value) for value in element.attrib.get(key, default).split()])


def _motion(joint, angles):
    """Transform of one joint at the given motor angles; mimic joints follow their motor."""
    origin = joint.find("origin")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = _rpy(*_floats(origin, "rpy")), _floats(origin, "xyz")
    mimic = joint.find("mimic")
    value = angles.get(joint.attrib["name"], 0.0)
    if mimic is not None:
        value = float(mimic.attrib["multiplier"]) * angles.get(mimic.attrib["joint"], 0.0)
    if joint.attrib["type"] == "fixed":
        return transform
    x, y, z = _floats(joint.find("axis"), "xyz")
    step = np.eye(4)
    if joint.attrib["type"] == "prismatic":
        step[:3, 3] = np.array([x, y, z]) * value
    else:
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        step[:3, :3] = np.eye(3) + np.sin(value) * cross + (1 - np.cos(value)) * cross @ cross
    return transform @ step


def _world(robot, link, **angles):
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    transform = np.eye(4)
    while link in by_child:
        joint = by_child[link]
        transform = _motion(joint, angles) @ transform
        link = joint.find("parent").attrib["link"]
    return transform


@pytest.fixture(scope="module")
def robot():
    return ET.fromstring(_xacro())


def test_tree_has_one_root_and_the_expected_links(robot):
    links = [link.attrib["name"] for link in robot.findall("link")]
    children = [joint.find("child").attrib["link"] for joint in robot.findall("joint")]

    assert robot.attrib["name"] == "elbo"
    assert sorted(links) == sorted(LINKS)
    assert sorted(children) == sorted(LINKS - {"base_link"})


def test_limits_match_the_design(robot):
    for name, (lower, upper) in LIMITS.items():
        joint = robot.find(f"joint[@name='{name}']")
        limit = joint.find("limit").attrib
        assert joint.attrib["type"] == "revolute"
        assert (float(limit["lower"]), float(limit["upper"])) == (lower, upper)
        assert (float(limit["effort"]), float(limit["velocity"])) == (2.94, 4.71)


def test_every_mesh_exists(robot):
    prefix = "package://elbo_description/"
    meshes = [mesh.attrib["filename"] for mesh in robot.findall(".//mesh")]
    assert len(meshes) == 20  # 10 parts, each used for display and for collision
    for uri in meshes:
        assert uri.startswith(prefix)
        assert (PACKAGE / uri.removeprefix(prefix)).is_file()


def test_total_mass_and_positive_inertias(robot):
    mass = sum(float(item.attrib["value"]) for item in robot.findall("link/inertial/mass"))
    assert mass == pytest.approx(0.942, abs=0.002)
    for inertia in robot.findall("link/inertial/inertia"):
        assert all(float(inertia.attrib[key]) > 0 for key in ("ixx", "iyy", "izz"))


def test_frames_at_zero(robot):
    tool = _world(robot, "tool0")
    assert np.allclose(tool[:3, 3], [0.3223, 0, 0.2185], atol=1e-3)
    assert np.allclose(tool[:3, 2], [1, 0, 0], atol=1e-3)  # +Z is the approach direction
    assert np.allclose(tool[:3, 1], [0, 0, 1], atol=1e-3)  # +Y points to the camera side
    camera = _world(robot, "camera_link")
    assert np.allclose(camera[:3, 3], [0.2348, 0, 0.2848], atol=1e-3)
    assert np.allclose(camera[:3, 0], [0.9063, 0, -0.4226], atol=1e-3)  # lens tilts 25 deg down
    optical = _world(robot, "camera_optical_frame")
    assert np.allclose(optical[:3, 2], camera[:3, 0], atol=1e-3)  # optical +Z is the lens axis
    assert np.allclose(_world(robot, "turret")[:2, 3], [0, 0], atol=1e-6)  # base_link is under joint_1


def test_positive_joint_directions(robot):
    """The calibration prompts describe these directions."""
    zero = _world(robot, "tool0")[:3, 3]
    assert _world(robot, "tool0", joint_1=0.2)[1, 3] > zero[1] + 0.05  # swings left
    for name in ("joint_2", "joint_3", "joint_5"):  # upper arm, forearm, gripper tip down
        assert _world(robot, "tool0", **{name: 0.2})[2, 3] < zero[2] - 0.02
    for name in ("joint_4", "joint_6"):  # counterclockwise from behind: the top moves left
        assert _world(robot, "camera_link", **{name: 0.2})[1, 3] > 0.01


def test_jaws_close_symmetrically(robot):
    def jaw_y(angle):
        return tuple(_world(robot, jaw, gripper=angle)[1, 3] for jaw in ("jaw_a", "jaw_b"))

    assert jaw_y(0.0) == pytest.approx((-0.02747, 0.02747), abs=1e-4)
    assert jaw_y(2.2028) == pytest.approx((-0.00214, 0.00214), abs=1e-4)


def test_mock_control_lists_the_motors_with_position_commands():
    control = ET.fromstring(_xacro("use_ros2_control:=true")).find("ros2_control")
    joints = control.findall("joint")
    assert [joint.attrib["name"] for joint in joints] == ACTUATED
    assert [joint.find("param[@name='id']").text for joint in joints] == ["1", "2", "3", "4", "5", "6", "7"]
    assert len(control.findall("./joint/command_interface[@name='position']")) == 7


def test_mock_start_pose_is_inside_the_limits():
    start = yaml.safe_load((PACKAGE / "config" / "initial_positions.yaml").read_text())["initial_positions"]
    assert start == {
        "joint_1": 0.0, "joint_2": -0.25, "joint_3": 0.15, "joint_4": 0.0, "joint_5": 1.05, "joint_6": 0.0,
        "gripper": 0.0,
    }


def test_read_only_control_has_no_commands_and_uses_the_given_files(tmp_path):
    limits = tmp_path / "limits.yaml"
    limits.write_text("joint_limits:\n" + "".join(f"  {n}: {{lower: -1.0, upper: 1.0}}\n" for n in ACTUATED))
    robot = ET.fromstring(_xacro(
        "use_ros2_control:=true",
        "ros2_control_plugin:=elbo_hardware/ElboHardwareInterface",
        "usb_port:=/dev/test-arm",
        "joint_config_file:=/tmp/state.yaml",
        f"joint_limits_file:={limits}",
        "command_hardware:=false",
    ))
    control = robot.find("ros2_control")
    params = {param.attrib["name"]: param.text for param in control.findall("./hardware/param")}
    assert control.find("./hardware/plugin").text == "elbo_hardware/ElboHardwareInterface"
    assert params == {"usb_port": "/dev/test-arm", "joint_config_file": "/tmp/state.yaml"}
    assert not control.findall("./joint/command_interface")
    assert float(robot.find("joint[@name='joint_1']/limit").attrib["lower"]) == -1.0


def test_prefix_reaches_every_link_and_joint():
    robot = ET.fromstring(_xacro("prefix:=left_", "use_ros2_control:=true"))
    names = [e.attrib["name"] for tag in ("link", "joint") for e in robot.findall(tag)]
    names += [e.attrib["link"] for tag in ("parent", "child") for e in robot.findall(f"joint/{tag}")]
    names += [e.attrib["joint"] for e in robot.findall("joint/mimic")]
    names += [e.attrib["name"] for e in robot.findall("ros2_control/joint")]
    assert all(name.startswith("left_") for name in names)


def test_gripper_lives_in_its_own_file():
    arm = (PACKAGE / "urdf" / "elbo_arm_macro.xacro").read_text()
    for name in ("jaw_", "pinion", "tool0", "gripper_frame_link", "camera"):
        assert name not in arm


def test_pixi_selects_the_bundled_ninja():
    # The environment ships ninja and the conda compilers but no make: without this, a machine with no system
    # build tools fails at "unable to find a build program corresponding to Unix Makefiles".
    import tomllib

    manifest = tomllib.loads((PACKAGE.parents[1] / "pixi.toml").read_text())
    assert manifest["activation"]["env"]["CMAKE_GENERATOR"] == "Ninja"
