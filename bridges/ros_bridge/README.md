# Connecting MetaDrive Simulator with ROS2

We provide an example bridge for connecting MetaDrive and ROS2 using zmq sockets, which publishes messages for camera
images, LiDAR point clouds, and object 3D bounding boxes.

## Installation

To install the bridge, first [install ROS2 **humble**](https://docs.ros.org/en/humble/Installation.html) and follow the scripts
below:

```bash
cd bridges/ros_bridge

# activate env
source /opt/ros/humble/setup.bash
# You may need to run init, if you are installing ros2 for the first time
sudo rosdep init 
# zmq should be installed with system python interpreter
pip install pyzmq  
rosdep update
rosdep install --from-paths src --ignore-src -y

# build
colcon build
source install/setup.bash
```

`rosdep install` reads the dependencies from `src/metadrive_example_bridge/package.xml`. That file declares only
`vision_msgs` and `vision_msgs_rviz_plugins`. The nodes and the launch file also use the ROS packages `rclpy`,
`sensor_msgs`, `geometry_msgs`, `std_msgs`, `builtin_interfaces`, `cv_bridge`, `launch`, `launch_ros`,
`ament_index_python` and `rviz2`, and the Python packages `numpy`, `cv2` (OpenCV) and `zmq`. If your ROS2
installation does not contain one of them, install it yourself.

`ros_socket_server.py` runs MetaDrive. The Python interpreter that runs it needs MetaDrive, the MetaDrive assets and
`pyzmq`.

## Usage

```bash
# Terminal 1, launch ROS publishers
ros2 launch metadrive_example_bridge metadrive_example_bridge.launch.py
# Terminal 2, launch socket server
python ros_socket_server.py 

```

The launch file starts the three publisher nodes and `rviz2`. The socket server opens the MetaDrive 3D window and
replays one nuScenes scenario from the MetaDrive assets. It stops when the episode terminates.

## What is published

After every environment step, the socket server sends one image, one lidar scan and one object list to the nodes.
Each node has a timer with a period of 0.05 seconds. On each tick the node waits for the next message from the
socket server and publishes it once. If several messages are waiting, the node keeps only the newest one. A node
publishes nothing while the socket server is not running.

| Topic | Message type | Content |
| --- | --- | --- |
| `metadrive/image` | `sensor_msgs/msg/Image` | The image of the main camera, which is the camera of the 3D window. The values are `uint8`. |
| `metadrive/lidar` | `sensor_msgs/msg/PointCloud2` | One point for each of the 120 lidar rays. The rays lie in one horizontal plane and reach 50 meters. A ray that hits nothing gives a point at 50 meters. The `z` value of every point is 1.0. |
| `metadrive/object` | `vision_msgs/msg/BoundingBox3DArray` | One box for each object that MetaDrive finds within about 50 meters of the ego vehicle. This includes objects that no lidar ray hits. The `z` value of every box center is 0. |

The points and the box centers are given relative to the ego vehicle. The origin is the position of the ego vehicle,
and the `x` axis points along its heading. The heading of a box is also relative to the heading of the ego vehicle.
The header of all three messages has `frame_id` set to `map`.

[Demo Video](https://www.youtube.com/watch?v=WWwdnURnOBM&list=TLGGdRGbC4RGzhAxNzEwMjAyMw)


## Known Issues
* If you are using the `conda`, it is very likely that the interpreter will not match the system interpreter 
and will be incompatible with ROS 2 binaries.
* The bridge is tested with ROS2 humble only.
