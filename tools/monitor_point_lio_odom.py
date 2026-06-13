#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import statistics
import time
from collections import deque

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def quat_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class OdomMonitor(Node):
    def __init__(self, topic: str, window_size: int):
        super().__init__("rmv_point_lio_odom_monitor")
        self.topic = topic
        self.last_msg = None
        self.last_stamp = None
        self.last_pos = None
        self.dx_hist = deque(maxlen=window_size)
        self.dy_hist = deque(maxlen=window_size)
        self.dz_hist = deque(maxlen=window_size)
        self.dyaw_hist = deque(maxlen=window_size)
        self.x_hist = deque(maxlen=window_size)
        self.y_hist = deque(maxlen=window_size)
        self.z_hist = deque(maxlen=window_size)
        self.msg_count = 0
        self.create_subscription(Odometry, topic, self.odom_cb, 50)

    def odom_cb(self, msg: Odometry):
        self.msg_count += 1
        self.last_msg = msg
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        self.x_hist.append(p.x)
        self.y_hist.append(p.y)
        self.z_hist.append(p.z)

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_pos is not None and self.last_stamp is not None:
            dx = p.x - self.last_pos[0]
            dy = p.y - self.last_pos[1]
            dz = p.z - self.last_pos[2]
            dyaw = yaw - self.last_pos[3]
            while dyaw > math.pi:
                dyaw -= 2.0 * math.pi
            while dyaw < -math.pi:
                dyaw += 2.0 * math.pi
            self.dx_hist.append(dx)
            self.dy_hist.append(dy)
            self.dz_hist.append(dz)
            self.dyaw_hist.append(math.degrees(dyaw))

        self.last_pos = (p.x, p.y, p.z, yaw)
        self.last_stamp = stamp

    @staticmethod
    def _std(values) -> float:
        if len(values) < 2:
            return 0.0
        return statistics.pstdev(values)

    def render(self):
        os.system("clear")
        print("Point-LIO Odom Monitor")
        print("=" * 72)
        print(f"topic: {self.topic}")
        print(f"messages: {self.msg_count}")

        if self.last_msg is None:
            print("\nwaiting for odometry...\n")
            print("tips:")
            print("  1) ensure Point-LIO is running")
            print("  2) check topic exists: ros2 topic list | grep mapped")
            print("  3) expected topic: /aft_mapped_to_init")
            return

        p = self.last_msg.pose.pose.position
        q = self.last_msg.pose.pose.orientation
        roll, pitch, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        v = self.last_msg.twist.twist.linear
        w = self.last_msg.twist.twist.angular

        print("\ncurrent pose")
        print("-" * 72)
        print(f"x: {p.x: .4f} m   y: {p.y: .4f} m   z: {p.z: .4f} m")
        print(
            f"roll: {math.degrees(roll): .3f} deg   "
            f"pitch: {math.degrees(pitch): .3f} deg   "
            f"yaw: {math.degrees(yaw): .3f} deg"
        )

        print("\ncurrent velocity")
        print("-" * 72)
        print(f"vx: {v.x: .4f}   vy: {v.y: .4f}   vz: {v.z: .4f} m/s")
        print(f"wx: {w.x: .4f}   wy: {w.y: .4f}   wz: {w.z: .4f} rad/s")

        print("\njitter indicators")
        print("-" * 72)
        print(
            f"sigma(pos): x={self._std(self.x_hist):.4f} m  "
            f"y={self._std(self.y_hist):.4f} m  z={self._std(self.z_hist):.4f} m"
        )
        print(
            f"sigma(step): dx={self._std(self.dx_hist):.4f} m  "
            f"dy={self._std(self.dy_hist):.4f} m  dz={self._std(self.dz_hist):.4f} m"
        )
        print(f"sigma(step_yaw): {self._std(self.dyaw_hist):.4f} deg")


def main():
    parser = argparse.ArgumentParser(description="Monitor Point-LIO odometry in a live terminal window.")
    parser.add_argument("--topic", default="/aft_mapped_to_init")
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--rate", type=float, default=10.0)
    args = parser.parse_args()

    rclpy.init()
    node = OdomMonitor(topic=args.topic, window_size=args.window)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            node.render()
            time.sleep(max(0.01, 1.0 / args.rate))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
