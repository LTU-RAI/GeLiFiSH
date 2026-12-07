#!/usr/bin/env python3
"""The GeLiFiSH node's live table: ``ros2 run gelifish_ros monitor [--topic /gelifish/stats]``.

Subscribes to the node's ``~/stats`` (one diagnostic_msgs/DiagnosticStatus per scan) and draws gelifish/table.py's
table in this terminal, redrawn in place; not on a terminal, one line per scan.  Ctrl-C ends it.
"""
import argparse
import sys

import rclpy
from diagnostic_msgs.msg import DiagnosticStatus
from rclpy.executors import ExternalShutdownException

from gelifish_table import KEYS, Table           # installed beside this script from python/gelifish/table.py


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="live table of the gelifish node's ~/stats")
    ap.add_argument("--topic", default="/gelifish/stats", help="the node's stats topic")
    a, ros_args = ap.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = rclpy.create_node("gelifish_monitor")
    table = Table(f"gelifish  {a.topic}") if sys.stdout.isatty() else None

    def on_stats(msg: DiagnosticStatus) -> None:
        d = {kv.key: kv.value for kv in msg.values}
        if table:
            table.step()
            table.add(d)
            table.draw()
        else:
            print("  ".join(f"{k} {d[k]}" for k in KEYS if k in d), flush=True)

    node.create_subscription(DiagnosticStatus, a.topic, on_stats, 10)
    if table:                                     # keeps the elapsed time and rate moving between scans
        node.create_timer(0.5, lambda: table.draw(force=True))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if table:
            table.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
