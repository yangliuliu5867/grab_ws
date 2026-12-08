#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""与 ~/motor.py 完全一致的交互式位置控制 + 后台全自动位置/转速/真实反馈电流曲线记录器。

操作方式与 motor.py 完全相同（全程由你手动输入角度控制，脚本绝不擅自乱跑）：
  - 输入角度数字回车（如 90、300、-300、0）：转到相对零点的目标角度（度）
  - 输入 hold / stop / s ：停在当前实际角度并保持
  - 输入 z / zero        ：将当前位置重新设为 0°
  - 输入 m 或 m 备注     ：在当前时刻打一个标记（如 m 空抓到底、m 夹紧物体），不影响电机控制
  - 输入 q 或按 Ctrl+C   ：立即输出 0 电流松开电机，并保存完整 CSV 曲线到 ~/m2006_calib_logs/
"""
from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
import queue
import select
import socket
import struct
import sys
import termios
import threading
import time
import tty

# ============================================================
# 与机载 ~/motor.py 完全一致的基础参数
# ============================================================
CAN_INTERFACE = "can0"
MOTOR_ID = 1
CONTROL_HZ = 100
CONTROL_DT = 1.0 / CONTROL_HZ

MAX_CURRENT_CMD = 8500
MAX_SPEED_RPM = 500.0
MAX_POSITION_DEG = 1200.0

ENCODER_RESOLUTION = 8192
GEAR_RATIO = 36.0
RAW_PER_AMP = 1000.0


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, output_limit=None, integral_limit=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.first_run = True

    def update(self, error, dt):
        if dt <= 0:
            return 0.0
        p = self.kp * error
        self.integral += error * dt
        if self.integral_limit is not None:
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        i = self.ki * self.integral
        if self.first_run:
            derivative = 0.0
            self.first_run = False
        else:
            derivative = (error - self.prev_error) / dt
        d = self.kd * derivative
        self.prev_error = error
        output = p + i + d
        if self.output_limit is not None:
            output = max(-self.output_limit, min(self.output_limit, output))
        return output


class EncoderTracker:
    def __init__(self):
        self.initialized = False
        self.last_encoder = 0
        self.total_count = 0

    def reset(self, encoder=None):
        self.total_count = 0
        if encoder is None:
            self.initialized = False
        else:
            self.last_encoder = encoder
            self.initialized = True

    def update(self, encoder):
        if not self.initialized:
            self.last_encoder = encoder
            self.initialized = True
            return self.total_count
        delta = encoder - self.last_encoder
        if delta > ENCODER_RESOLUTION / 2:
            delta -= ENCODER_RESOLUTION
        elif delta < -ENCODER_RESOLUTION / 2:
            delta += ENCODER_RESOLUTION
        self.total_count += delta
        self.last_encoder = encoder
        return self.total_count


class M2006Recorder:
    def __init__(self, can_interface=CAN_INTERFACE, motor_id=MOTOR_ID, gear_ratio=GEAR_RATIO):
        self.can_interface = can_interface
        self.motor_id = motor_id
        self.gear_ratio = gear_ratio
        self.command_id = 0x200 if self.motor_id <= 4 else 0x1FF
        self.feedback_id = 0x200 + self.motor_id

        self.encoder_raw = 0
        self.speed_rpm_motor = 0
        self.current_raw = 0
        self.position_rad = 0.0
        self.speed_rpm = 0.0
        self.last_feedback_time = 0.0

        self.encoder_tracker = EncoderTracker()
        self.sock = None
        self.running = False
        self.recv_thread = None
        self.lock = threading.Lock()

        self.speed_pid = PID(kp=35.0, ki=0.5, kd=0.0, output_limit=MAX_CURRENT_CMD, integral_limit=3000)
        self.position_pid = PID(kp=140.0, ki=0.0, kd=1.0, output_limit=MAX_SPEED_RPM)

    def open(self):
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((self.can_interface,))
        self.sock.settimeout(0.1)
        self.running = True
        self.recv_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.recv_thread.start()
        print(f"[M2006] CAN opened: {self.can_interface} | motor ID: {self.motor_id} (0x{self.feedback_id:X})")

    def close(self):
        self.running = False
        for _ in range(10):
            try:
                self.set_current(0)
            except Exception:
                pass
            time.sleep(0.005)
        if self.recv_thread:
            self.recv_thread.join(timeout=0.5)
        if self.sock:
            self.sock.close()
        print("[M2006] closed (已输出零电流)")

    def set_current(self, current_cmd):
        current_cmd = int(max(-MAX_CURRENT_CMD, min(MAX_CURRENT_CMD, current_cmd)))
        currents = [0, 0, 0, 0]
        index = (self.motor_id - 1) if self.motor_id <= 4 else (self.motor_id - 5)
        currents[index] = current_cmd
        data = struct.pack(">hhhh", *currents)
        frame = struct.pack("=IB3x8s", self.command_id, 8, data)
        self.sock.send(frame)

    def _receive_loop(self):
        while self.running:
            try:
                frame = self.sock.recv(16)
            except socket.timeout:
                continue
            except Exception:
                continue
            if len(frame) < 16:
                continue
            can_id, dlc, data = struct.unpack("=IB3x8s", frame[:16])
            if can_id & (socket.CAN_ERR_FLAG | socket.CAN_RTR_FLAG):
                continue
            can_id &= socket.CAN_EFF_MASK
            if can_id != self.feedback_id or (dlc != 0 and dlc < 6):
                continue
            encoder = struct.unpack(">H", data[0:2])[0]
            speed_motor_rpm = struct.unpack(">h", data[2:4])[0]
            current = struct.unpack(">h", data[4:6])[0]
            total_count = self.encoder_tracker.update(encoder)
            motor_pos_rad = total_count / ENCODER_RESOLUTION * 2.0 * math.pi
            with self.lock:
                self.encoder_raw = encoder
                self.speed_rpm_motor = speed_motor_rpm
                self.current_raw = current
                self.position_rad = motor_pos_rad / self.gear_ratio
                self.speed_rpm = speed_motor_rpm / self.gear_ratio
                self.last_feedback_time = time.monotonic()

    def feedback_alive(self, timeout=0.2):
        with self.lock:
            return (time.monotonic() - self.last_feedback_time) < timeout

    def zero_position(self):
        with self.lock:
            self.encoder_tracker.reset(self.encoder_raw)
            self.position_rad = 0.0
        self.position_pid.reset()
        self.speed_pid.reset()

    def interactive_position_and_record(self, csv_path: Path):
        command_queue = queue.Queue()
        tag_queue = queue.Queue()
        stop_event = threading.Event()
        status_lock = threading.Lock()
        status = {
            "feedback": False,
            "target_deg": 0.0,
            "current_deg": 0.0,
            "error_deg": 0.0,
            "rpm": 0.0,
            "cmd_cur": 0.0,
            "fb_cur_raw": 0,
            "fb_cur_amp": 0.0,
            "samples": 0,
        }

        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        writer.writerow([
            "t_s", "target_deg", "pos_deg", "pos_rad", "error_deg",
            "out_rpm", "cmd_cur_raw", "fb_cur_raw", "fb_cur_amp", "event_tag",
        ])
        csv_file.flush()

        def control_loop():
            target_position_rad = 0.0
            start_mono = time.monotonic()
            last_time = start_mono
            flush_counter = 0
            self.position_pid.reset()
            self.speed_pid.reset()

            try:
                while not stop_event.is_set():
                    event_tags = []
                    while True:
                        try:
                            kind, payload = command_queue.get_nowait()
                            if kind == "zero":
                                self.zero_position()
                                target_position_rad = 0.0
                                event_tags.append("ZERO")
                            elif kind == "target":
                                target_position_rad = payload
                                self.position_pid.reset()
                                self.speed_pid.reset()
                                event_tags.append(f"CMD_{math.degrees(payload):.1f}deg")
                        except queue.Empty:
                            break
                    while True:
                        try:
                            event_tags.append(tag_queue.get_nowait())
                        except queue.Empty:
                            break

                    now = time.monotonic()
                    dt = now - last_time
                    if dt < CONTROL_DT:
                        time.sleep(CONTROL_DT - dt)
                        continue
                    last_time = now

                    if not self.feedback_alive():
                        self.set_current(0)
                        with status_lock:
                            status["feedback"] = False
                            status["cmd_cur"] = 0.0
                        continue

                    with self.lock:
                        current_position = self.position_rad
                        current_rpm = self.speed_rpm
                        fb_cur_raw = self.current_raw

                    position_error = target_position_rad - current_position
                    target_rpm = self.position_pid.update(position_error, dt)
                    speed_error = target_rpm - current_rpm
                    current_cmd = self.speed_pid.update(speed_error, dt)
                    self.set_current(current_cmd)

                    t_rel = now - start_mono
                    cur_deg = math.degrees(current_position)
                    tgt_deg = math.degrees(target_position_rad)
                    err_deg = math.degrees(position_error)
                    fb_amp = fb_cur_raw / RAW_PER_AMP
                    tag_str = "|".join(event_tags)

                    writer.writerow([
                        f"{t_rel:.4f}",
                        f"{tgt_deg:.3f}",
                        f"{cur_deg:.3f}",
                        f"{current_position:.5f}",
                        f"{err_deg:.3f}",
                        f"{current_rpm:.2f}",
                        f"{int(round(current_cmd))}",
                        f"{fb_cur_raw}",
                        f"{fb_amp:.4f}",
                        tag_str,
                    ])
                    flush_counter += 1
                    if flush_counter >= 20 or tag_str:
                        csv_file.flush()
                        flush_counter = 0

                    with status_lock:
                        status["feedback"] = True
                        status["target_deg"] = tgt_deg
                        status["current_deg"] = cur_deg
                        status["error_deg"] = err_deg
                        status["rpm"] = current_rpm
                        status["cmd_cur"] = current_cmd
                        status["fb_cur_raw"] = fb_cur_raw
                        status["fb_cur_amp"] = fb_amp
                        status["samples"] += 1
            finally:
                csv_file.flush()
                for _ in range(10):
                    try:
                        self.set_current(0)
                    except Exception:
                        pass
                    time.sleep(0.005)

        def submit_command(raw_cmd: str):
            cmd = raw_cmd.strip()
            low = cmd.lower()
            if not cmd:
                return True, ""
            if low in {"q", "quit", "exit"}:
                return False, "正在保存并退出"
            if low in {"hold", "stop", "s"}:
                with self.lock:
                    pos_rad = self.position_rad
                deg = math.degrees(pos_rad)
                command_queue.put(("target", pos_rad))
                tag_queue.put(f"HOLD_{deg:.1f}deg")
                return True, f"保持当前位置 {deg:.1f}°"
            if low in {"z", "zero"}:
                command_queue.put(("zero", 0.0))
                return True, "已将当前位置重新清零为 0.0°"
            if low == "m" or low.startswith("m "):
                label = cmd[1:].strip() or "MARK"
                tag_queue.put(f"MARK:{label}")
                return True, f"已打标记 [{label}]"
            try:
                target_deg = float(low)
            except ValueError:
                return True, "输入角度数字 | hold(停住) | z(清零) | m 标签(打点) | q(退出)"
            limited_deg = max(-MAX_POSITION_DEG, min(MAX_POSITION_DEG, target_deg))
            command_queue.put(("target", math.radians(limited_deg)))
            if limited_deg != target_deg:
                return True, f"已限制为 {limited_deg:.1f}°"
            return True, f"已设置目标 {limited_deg:.1f}°"

        def status_line(notice: str) -> str:
            with status_lock:
                s = dict(status)
            if not s["feedback"]:
                text = "状态: 等待电机反馈(输出0)"
            else:
                text = (
                    f"目标:{s['target_deg']:6.1f}° | "
                    f"当前:{s['current_deg']:6.1f}° | "
                    f"误差:{s['error_deg']:+6.1f}° | "
                    f"RPM:{s['rpm']:6.1f} | "
                    f"I命令:{s['cmd_cur']:+5.0f} | "
                    f"I反馈:{s['fb_cur_amp']:+5.2f}A({s['fb_cur_raw']:+5d}) | "
                    f"已录:{s['samples']}点"
                )
            if notice:
                text += f"  [{notice}]"
            return text

        control_thread = threading.Thread(target=control_loop, daemon=True)
        control_thread.start()

        print(f"\n[手动位置控制 + 100Hz 实时录波] 正在自动保存到: {csv_path}")
        print("命令与 motor.py 完全一致：")
        print("  输入角度数字回车 -> 转到该角度（如 90, 360, -360, 0）")
        print("  hold 或 s       -> 锁定保持在当前实际位置")
        print("  z               -> 将当前位置重新设为 0°")
        print("  m 备注          -> 打书签标记（如: m 空抓到底 / m 夹紧物体）")
        print("  q               -> 输出零电流退出并完成保存\n")

        input_buffer = ""
        notice = "启动零点=0°"
        old_terminal = None
        first_render = True

        def render():
            nonlocal first_render
            if not first_render:
                sys.stdout.write("\r\033[1A")
            sys.stdout.write("\033[2K" + status_line(notice) + "\n")
            sys.stdout.write("\033[2K输入目标角度 > " + input_buffer)
            sys.stdout.flush()
            first_render = False

        try:
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                while True:
                    command = input("输入目标角度 > ")
                    keep_running, msg = submit_command(command)
                    if msg:
                        notice = msg
                    if not keep_running:
                        break
            else:
                input_fd = sys.stdin.fileno()
                old_terminal = termios.tcgetattr(input_fd)
                tty.setcbreak(input_fd)
                render()
                while True:
                    readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                    if readable:
                        char = sys.stdin.read(1)
                        if char == "\x03":
                            raise KeyboardInterrupt
                        if char in {"\r", "\n"}:
                            command = input_buffer
                            input_buffer = ""
                            keep_running, msg = submit_command(command)
                            if msg:
                                notice = msg
                            if not keep_running:
                                break
                        elif char in {"\x7f", "\b"}:
                            input_buffer = input_buffer[:-1]
                        elif char == "\x1b":
                            continue
                        elif char.isprintable():
                            input_buffer += char
                    render()
        except (KeyboardInterrupt, EOFError):
            notice = "正在退出"
        finally:
            if old_terminal is not None:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_terminal)
            sys.stdout.write("\n")
            sys.stdout.flush()
            stop_event.set()
            control_thread.join(timeout=1.0)
            csv_file.close()
            self.set_current(0)
            print(f"[录波完成] 已输出零电流，完整位置-电流数据已保存至:\n  {csv_path}")


def main():
    out_dir = Path.home() / "m2006_calib_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"motor_record_{stamp}.csv"

    motor = M2006Recorder()
    motor.open()
    try:
        print("等待 CAN 反馈...")
        timeout = time.monotonic() + 3.0
        while not motor.feedback_alive():
            if time.monotonic() > timeout:
                print("3 秒内没有收到 M2006 反馈，请检查电调供电和 can0！")
                return
            time.sleep(0.01)
        motor.zero_position()
        print("收到电机反馈，已将当前启动位置定义为 0.0°。")
        motor.interactive_position_and_record(csv_path)
    finally:
        motor.close()


if __name__ == "__main__":
    main()
