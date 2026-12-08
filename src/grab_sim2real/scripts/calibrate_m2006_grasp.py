#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive bench calibration & position-current curve recorder for DJI M2006 + C610.

Pure Python 3.8+ stdlib script (no ROS or third-party dependencies required).
Compatible with Jetson Orin NX custom `gs_usb_5.10` SocketCAN (`dlc == 0`).

Measures and outputs:
1. Closing direction (`+1` or `-1`), full-stroke angle, `spool_radius_m`, `delta_max_m`, `v_max_m_s`;
2. 200 Hz Empty-Close curve (startup current spike duration, free-running friction current, end-stop angle);
3. 200 Hz Object-Grasp & Hold curve (contact angle margin vs empty end-stop, steady clamping current,
   2.6 A continuous hold pull-test);
4. Saves full CSV/JSON logs to `~/m2006_calib_logs/` and prints a ready-to-paste `sim2real_grasp.yaml` block.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import socket
import struct
import threading
import time

ENCODER_RESOLUTION = 8192
RAW_PER_AMP = 1000.0  # C610: [-10000, 10000] <-> [-10.0 A, 10.0 A]


class SimplePID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 output_limit: float | None = None, integral_limit: float | None = None):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.first_run = True

    def update(self, error: float, dt: float, *, limit_override: float | None = None) -> float:
        if dt <= 0.0:
            return 0.0
        lim = self.output_limit if limit_override is None else float(limit_override)
        p = self.kp * error
        cand_i = self.integral + error * dt
        if self.integral_limit is not None:
            cand_i = max(-self.integral_limit, min(self.integral_limit, cand_i))
        d = 0.0 if self.first_run else (error - self.prev_error) / dt
        self.first_run = False
        self.prev_error = error
        out = p + self.ki * cand_i + self.kd * d
        if lim is not None:
            clamped = max(-lim, min(lim, out))
            if abs(out) <= lim or (error * cand_i < 0.0):
                self.integral = cand_i
            return clamped
        self.integral = cand_i
        return out


class BenchM2006:
    def __init__(self, can_interface: str = 'can0', motor_id: int = 1, gear_ratio: float = 36.0):
        self.can_interface = can_interface
        self.motor_id = int(motor_id)
        self.gear_ratio = float(gear_ratio)
        self.command_id = 0x200 if self.motor_id <= 4 else 0x1FF
        self.feedback_id = 0x200 + self.motor_id

        self.lock = threading.Lock()
        self.initialized = False
        self.last_enc = 0
        self.total_counts = 0
        self.encoder_raw = 0
        self.motor_rpm = 0
        self.output_rpm = 0.0
        self.output_rad = 0.0
        self.current_raw = 0
        self.last_rx_mono = 0.0

        self.sock: socket.socket | None = None
        self.running = False
        self.rx_thread: threading.Thread | None = None

        self.pos_pid = SimplePID(kp=80.0, ki=0.0, kd=1.0, output_limit=250.0)
        self.speed_pid = SimplePID(kp=8.0, ki=0.2, kd=0.0, output_limit=5000.0, integral_limit=2500.0)

    def open(self):
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((self.can_interface,))
        self.sock.settimeout(0.05)
        self.running = True
        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.rx_thread.start()

    def close(self):
        self.running = False
        for _ in range(10):
            try:
                self.send_current(0)
            except Exception:
                pass
            time.sleep(0.004)
        if self.rx_thread is not None:
            self.rx_thread.join(timeout=0.5)
        if self.sock is not None:
            self.sock.close()

    def alive(self, timeout: float = 0.25) -> bool:
        with self.lock:
            return (time.monotonic() - self.last_rx_mono) <= timeout

    def zero_here(self):
        with self.lock:
            self.total_counts = 0
            self.output_rad = 0.0
        self.pos_pid.reset()
        self.speed_pid.reset()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                'enc': self.encoder_raw,
                'pos_rad': self.output_rad,
                'pos_deg': math.degrees(self.output_rad),
                'out_rpm': self.output_rpm,
                'motor_rpm': self.motor_rpm,
                'fb_cur_raw': self.current_raw,
                'fb_cur_amp': self.current_raw / RAW_PER_AMP,
            }

    def send_current(self, current_cmd: int):
        if self.sock is None:
            return
        cmd = int(max(-8000, min(8000, current_cmd)))
        slots = [0, 0, 0, 0]
        slots[(self.motor_id - 1) % 4] = cmd
        payload = struct.pack('>hhhh', *slots)
        frame = struct.pack('=IB3x8s', self.command_id, 8, payload)
        self.sock.send(frame)

    def _rx_loop(self):
        while self.running:
            try:
                frame = self.sock.recv(16)
            except socket.timeout:
                continue
            except OSError:
                continue
            if len(frame) < 16:
                continue
            cid, dlc, data = struct.unpack('=IB3x8s', frame[:16])
            if cid & (socket.CAN_ERR_FLAG | socket.CAN_RTR_FLAG):
                continue
            # Compatible with Orin NX custom gs_usb_5.10 where dlc == 0
            if (cid & socket.CAN_EFF_MASK) != self.feedback_id or (dlc != 0 and dlc < 6):
                continue
            enc, mrpm, cur = struct.unpack('>Hhh', data[0:6])
            with self.lock:
                if not self.initialized:
                    self.last_enc = enc
                    self.initialized = True
                else:
                    diff = enc - self.last_enc
                    if diff > ENCODER_RESOLUTION // 2:
                        diff -= ENCODER_RESOLUTION
                    elif diff < -(ENCODER_RESOLUTION // 2):
                        diff += ENCODER_RESOLUTION
                    self.total_counts += diff
                    self.last_enc = enc
                self.encoder_raw = enc
                self.motor_rpm = mrpm
                self.output_rpm = mrpm / self.gear_ratio
                self.output_rad = (self.total_counts / ENCODER_RESOLUTION) * (2.0 * math.pi) / self.gear_ratio
                self.current_raw = cur
                self.last_rx_mono = time.monotonic()

    def move_to_deg(
        self,
        target_deg: float,
        *,
        duration_s: float,
        max_rpm: float = 250.0,
        max_current_raw: int = 4500,
        phase_name: str = 'move',
        record_list: list | None = None,
        t0_mono: float | None = None,
        soft_end_deg: float | None = None,
        soft_end_current_raw: int = 2400,
    ):
        """Run 200 Hz cascade position->speed->current loop while recording telemetry."""
        dt_nom = 0.005  # 200 Hz sampling & control
        target_rad = math.radians(target_deg)
        self.pos_pid.output_limit = float(max_rpm)
        self.pos_pid.reset()
        self.speed_pid.reset()

        start = time.monotonic()
        if t0_mono is None:
            t0_mono = start
        last = start
        next_print = start

        while True:
            now = time.monotonic()
            if now - start >= duration_s:
                break
            dt = now - last
            if dt < dt_nom:
                time.sleep(dt_nom - dt)
                continue
            last = now

            if not self.alive():
                self.send_current(0)
                continue

            s = self.snapshot()
            pos_err = target_rad - s['pos_rad']
            rpm_cmd = self.pos_pid.update(pos_err, dt)

            cur_lim = max_current_raw
            if soft_end_deg is not None and abs(s['pos_deg']) >= 0.93 * abs(soft_end_deg):
                # Cap end-stop impact current gently near full empty closure
                cur_lim = min(cur_lim, soft_end_current_raw)

            cur_cmd = int(round(self.speed_pid.update(rpm_cmd - s['out_rpm'], dt, limit_override=cur_lim)))
            self.send_current(cur_cmd)

            if record_list is not None:
                record_list.append({
                    't_s': round(now - t0_mono, 4),
                    'phase': phase_name,
                    'target_deg': round(target_deg, 2),
                    'pos_deg': round(s['pos_deg'], 3),
                    'pos_rad': round(s['pos_rad'], 5),
                    'out_rpm': round(s['out_rpm'], 2),
                    'cmd_cur_raw': cur_cmd,
                    'fb_cur_raw': s['fb_cur_raw'],
                    'fb_cur_amp': round(s['fb_cur_amp'], 4),
                })

            if now >= next_print:
                next_print = now + 0.1
                print(
                    f"\r[{phase_name:14s}] pos={s['pos_deg']:7.1f}°/{target_deg:7.1f}° | "
                    f"rpm={s['out_rpm']:6.1f} | I_fb={s['fb_cur_amp']:+5.2f} A ({s['fb_cur_raw']:+5d})",
                    end='',
                    flush=True,
                )
        print()


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def analyze_curves(
    direction: int,
    empty_target_deg: float,
    spool_radius_m: float,
    empty_rows: list[dict],
    grasp_rows: list[dict],
) -> dict:
    def signed_amp(row):
        return float(direction) * float(row['fb_cur_amp'])

    def signed_deg(row):
        return float(direction) * float(row['pos_deg'])

    def signed_rpm(row):
        return float(direction) * float(row['out_rpm'])

    # 1) Empty close analysis
    empty_close_rows = [r for r in empty_rows if r['phase'] == 'empty_close']
    t0_e = empty_close_rows[0]['t_s'] if empty_close_rows else 0.0
    startup_amps = [signed_amp(r) for r in empty_close_rows if (r['t_s'] - t0_e) <= 0.10]
    cruise_rows = [
        r for r in empty_close_rows
        if (r['t_s'] - t0_e) > 0.10
        and signed_deg(r) < 0.88 * abs(empty_target_deg)
        and signed_rpm(r) > 25.0
    ]
    cruise_amps = [signed_amp(r) for r in cruise_rows]
    cruise_rpms = [signed_rpm(r) for r in cruise_rows]
    empty_end_deg = max((signed_deg(r) for r in empty_close_rows), default=abs(empty_target_deg))

    # Reach time from 5% to 95% of empty stroke
    t_5 = next((r['t_s'] for r in empty_close_rows if signed_deg(r) >= 0.05 * empty_end_deg), t0_e)
    t_95 = next((r['t_s'] for r in empty_close_rows if signed_deg(r) >= 0.95 * empty_end_deg), t0_e + 0.9)
    full_close_s = max(0.15, (t_95 - t_5) / 0.90)

    # 2) Object grasp & hold analysis
    obj_close_rows = [r for r in grasp_rows if r['phase'] == 'grasp_close']
    obj_hold_rows = [r for r in grasp_rows if r['phase'] == 'grasp_hold']
    t0_g = obj_close_rows[0]['t_s'] if obj_close_rows else 0.0
    stalled_contact_rows = [
        r for r in obj_close_rows
        if (r['t_s'] - t0_g) > 0.12 and abs(signed_rpm(r)) < 8.0
    ]
    contact_amps = [signed_amp(r) for r in stalled_contact_rows]
    hold_amps = [signed_amp(r) for r in obj_hold_rows]
    grasp_stop_deg = _percentile([signed_deg(r) for r in (stalled_contact_rows or obj_hold_rows)], 0.50)

    empty_close_delta_m = math.radians(empty_end_deg) * spool_radius_m
    grasp_delta_m = math.radians(grasp_stop_deg) * spool_radius_m
    stroke_margin_m = empty_close_delta_m - grasp_delta_m

    peak_rpm = _percentile(cruise_rpms, 0.85) if cruise_rpms else 180.0
    v_max_m_s = (peak_rpm * 2.0 * math.pi / 60.0) * spool_radius_m

    coulomb_amp = max(0.10, round(_percentile(cruise_amps, 0.60), 3)) if cruise_amps else 0.25
    cruise_p95_amp = _percentile(cruise_amps, 0.95) if cruise_amps else 0.65
    contact_median_amp = _percentile(contact_amps, 0.50) if contact_amps else 2.20
    hold_median_amp = _percentile(hold_amps, 0.50) if hold_amps else 2.00

    # Recommended threshold sits safely above free-running P95 and below clamped steady current
    rec_thresh_amp = round(max(cruise_p95_amp + 0.45, 0.55 * contact_median_amp), 2)
    rec_release_amp = round(max(cruise_p95_amp + 0.20, 0.65 * rec_thresh_amp), 2)
    rec_empty_margin_m = round(max(0.005, min(0.015, 0.40 * max(0.010, stroke_margin_m))), 4)

    return {
        'direction': direction,
        'spool_radius_m': round(spool_radius_m, 6),
        'empty_close_deg': round(empty_end_deg, 2),
        'object_grasp_deg': round(grasp_stop_deg, 2),
        'angle_margin_deg': round(empty_end_deg - grasp_stop_deg, 2),
        'empty_close_delta_m': round(empty_close_delta_m, 4),
        'delta_max_m': round(max(0.01, empty_close_delta_m - 0.002), 4),
        'object_grasp_delta_m': round(grasp_delta_m, 4),
        'stroke_margin_m': round(stroke_margin_m, 4),
        'estimated_full_close_time_s': round(full_close_s, 3),
        'v_max_m_s': round(max(0.05, v_max_m_s), 4),
        'startup_spike_peak_amp': round(max(startup_amps, default=0.0), 3),
        'free_cruise_median_amp': coulomb_amp,
        'free_cruise_p95_amp': round(cruise_p95_amp, 3),
        'clamped_peak_median_amp': round(contact_median_amp, 3),
        'hold_steady_median_amp': round(hold_median_amp, 3),
        'recommended_yaml': {
            'calibrated': True,
            'direction': direction,
            'spool_radius_m': round(spool_radius_m, 6),
            'delta_max_m': round(max(0.01, empty_close_delta_m - 0.002), 4),
            'empty_close_delta_m': round(empty_close_delta_m, 4),
            'v_max_m_s': round(max(0.05, v_max_m_s), 4),
            'coulomb_friction_amp': coulomb_amp,
            'contact_current_thresh_amp': rec_thresh_amp,
            'release_current_hysteresis_amp': rec_release_amp,
            'empty_stroke_margin_m': rec_empty_margin_m,
        },
    }


def main():
    parser = argparse.ArgumentParser(description='Interactive M2006 stroke & current-grasp calibrator')
    parser.add_argument('--can', default='can0', help='SocketCAN interface (default: can0)')
    parser.add_argument('--id', type=int, default=1, help='C610 motor ID 1..8 (default: 1)')
    parser.add_argument('--gear', type=float, default=36.0, help='Gear ratio (default: 36.0)')
    parser.add_argument('--max-rpm', type=float, default=250.0, help='Closing output shaft RPM (default: 250)')
    parser.add_argument('--close-current', type=int, default=4500, help='Peak closing current raw (default: 4500 = 4.5A)')
    parser.add_argument('--hold-current', type=int, default=2600, help='Continuous hold current raw (default: 2600 = 2.6A)')
    args = parser.parse_args()

    motor = BenchM2006(args.can, args.id, args.gear)
    motor.open()

    try:
        print(f'正在连接 {args.can} 上的 M2006 (ID={args.id})...')
        t_wait = time.monotonic() + 3.0
        while not motor.alive():
            if time.monotonic() > t_wait:
                print('错误：3 秒内未收到 M2006 反馈，请检查电调供电与 can0 状态！')
                return
            time.sleep(0.02)
        print('连接成功！当前反馈:', motor.snapshot())

        print('\n==================== 第 1 步：确定零位与完全闭合角度 ====================')
        input('请先确保夹爪处于【完全展开】位置，且中间无障碍物，然后按 Enter 将当前位置设为 0° > ')
        motor.zero_here()
        print('已将完全展开位置设为 0.0°！')

        print('\n用法说明：')
        print('  - 如果你已知完全闭合总角度：直接输入 f 角度（例如: f 540 或 f -540）')
        print('  - 如果需要慢慢点动寻找闭合点：输入相对增量（例如: +60 或 -60），两爪刚好接触时输入 ok')
        empty_close_deg = None
        while empty_close_deg is None:
            cur_deg = motor.snapshot()['pos_deg']
            raw = input(f'[当前 {cur_deg:.1f}°] 输入 (f 总角度 / +60 / -60 / ok) > ').strip().lower()
            if not raw:
                continue
            if raw == 'ok':
                if abs(cur_deg) < 15.0:
                    print('当前角度太小 (<15°)，请先点动到完全闭合位置再输入 ok！')
                    continue
                empty_close_deg = cur_deg
                break
            if raw.startswith('f'):
                try:
                    val = float(raw[1:].strip())
                    if abs(val) < 15.0:
                        print('完全闭合总角度绝对值需 >= 15°')
                        continue
                    empty_close_deg = val
                    break
                except ValueError:
                    print('格式示例: f 540 或 f -540')
                    continue
            try:
                step_deg = float(raw)
            except ValueError:
                print('请输入相对点动度数（如 +60、-60）、直接总角度（如 f 540）或 ok')
                continue
            jog_target = max(-1400.0, min(1400.0, cur_deg + step_deg))
            motor.move_to_deg(jog_target, duration_s=1.0, max_rpm=90.0, max_current_raw=2200, phase_name='jog')

        direction = 1 if empty_close_deg >= 0.0 else -1
        print(f'\n已锁定完全闭合角度: {empty_close_deg:.1f}° (收爪方向 direction = {direction:+d})')
        if abs(motor.snapshot()['pos_deg']) > 3.0:
            print('正在退回 0.0° 完全展开位置...')
            motor.move_to_deg(0.0, duration_s=1.5, max_rpm=120.0, max_current_raw=2500, phase_name='return_open')
        motor.send_current(0)

        stroke_cm_str = input(
            '\n请输入从完全展开到完全闭合的【收绳总行程 cm】（直接回车默认按仿真 17.68 cm 估算，也可填你尺子量的收线长度 cm）> '
        ).strip()
        total_stroke_m = 0.1768 if not stroke_cm_str else max(0.01, float(stroke_cm_str) / 100.0)
        spool_radius_m = total_stroke_m / max(0.1, abs(math.radians(empty_close_deg)))
        print(f'等效卷筒半径 spool_radius_m = {spool_radius_m:.6f} m/rad (总行程 {total_stroke_m*100:.2f} cm)')

        all_records: list[dict] = []
        t_global = time.monotonic()

        print('\n==================== 第 2 步：采集【空抓到底】位置-电流基线 ====================')
        input('请确认两爪之间【没有任何物体】，按 Enter 开始 1 次全速空抓并自动弹回 0° > ')
        empty_records: list[dict] = []
        motor.move_to_deg(
            empty_close_deg,
            duration_s=1.6,
            max_rpm=args.max_rpm,
            max_current_raw=args.close_current,
            phase_name='empty_close',
            record_list=empty_records,
            t0_mono=t_global,
            soft_end_deg=empty_close_deg,
            soft_end_current_raw=2600,
        )
        motor.move_to_deg(
            0.0,
            duration_s=1.4,
            max_rpm=150.0,
            max_current_raw=2500,
            phase_name='empty_open',
            record_list=empty_records,
            t0_mono=t_global,
        )
        motor.send_current(0)
        all_records.extend(empty_records)

        print('\n==================== 第 3 步：采集【夹住目标物 + 持续保持】曲线 ====================')
        input('现在请把【被抓物体】放到两爪正中间，按 Enter 开始合拢夹取 > ')
        grasp_records: list[dict] = []
        motor.move_to_deg(
            empty_close_deg,
            duration_s=1.4,
            max_rpm=args.max_rpm,
            max_current_raw=args.close_current,
            phase_name='grasp_close',
            record_list=grasp_records,
            t0_mono=t_global,
        )
        print(f'已切换至持续夹持电流限制 ({args.hold_current / 1000.0:.2f} A)，保持 3.0 秒——现在可以用手轻拽物体测试夹持力！')
        motor.move_to_deg(
            empty_close_deg,
            duration_s=3.0,
            max_rpm=60.0,
            max_current_raw=args.hold_current,
            phase_name='grasp_hold',
            record_list=grasp_records,
            t0_mono=t_global,
        )
        input('测试完成！请扶住物体，按 Enter 自动张开夹爪回到 0° > ')
        motor.move_to_deg(
            0.0,
            duration_s=1.4,
            max_rpm=150.0,
            max_current_raw=2500,
            phase_name='grasp_release',
            record_list=grasp_records,
            t0_mono=t_global,
        )
        motor.send_current(0)
        all_records.extend(grasp_records)

        summary = analyze_curves(direction, empty_close_deg, spool_radius_m, empty_records, grasp_records)

        out_dir = Path.home() / 'm2006_calib_logs'
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = out_dir / f'm2006_curve_{stamp}.csv'
        json_path = out_dir / f'm2006_summary_{stamp}.json'

        if all_records:
            with csv_path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
                writer.writeheader()
                writer.writerows(all_records)
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

        print('\n==================== 标定与判抓阈值分析结果 ====================')
        print(f"1. 空抓完全闭合角度 : {summary['empty_close_deg']:.1f}°  (行程 {summary['empty_close_delta_m']*100:.2f} cm, 全程闭合耗时 ~{summary['estimated_full_close_time_s']:.2f} s)")
        print(f"2. 夹住物体停止角度 : {summary['object_grasp_deg']:.1f}°  (行程 {summary['object_grasp_delta_m']*100:.2f} cm)")
        print(f"3. 物体 vs 空抓余量 : {summary['angle_margin_deg']:.1f}°  ({summary['stroke_margin_m']*100:.2f} cm) -> {'区分度极佳!' if summary['stroke_margin_m'] >= 0.012 else '注意：余量较小，请核对物体宽度!'}")
        print(f"4. 启动加速尖峰电流 : {summary['startup_spike_peak_amp']:.2f} A  (由 startup_blanking_s + 低速门控过滤)")
        print(f"5. 空载运行电流(中位/P95): {summary['free_cruise_median_amp']:.2f} A / {summary['free_cruise_p95_amp']:.2f} A")
        print(f"6. 夹住物体稳态电流 : 峰值段 {summary['clamped_peak_median_amp']:.2f} A | 保持段 {summary['hold_steady_median_amp']:.2f} A")
        print(f"\n原始 200Hz 曲线已保存至: {csv_path}")
        print(f"标定汇总 JSON 已保存至: {json_path}")

        ry = summary['recommended_yaml']
        print('\n----- 可直接填入 sim2real_grasp.yaml 的推荐参数 -----')
        print(f"""actuator:
  calibrated: true
  direction: {ry['direction']}
  spool_radius_m: {ry['spool_radius_m']}
  delta_max_m: {ry['delta_max_m']}
  empty_close_delta_m: {ry['empty_close_delta_m']}
  v_max_m_s: {ry['v_max_m_s']}
  current_grasp:
    coulomb_friction_amp: {ry['coulomb_friction_amp']}
    contact_current_thresh_amp: {ry['contact_current_thresh_amp']}
    release_current_hysteresis_amp: {ry['release_current_hysteresis_amp']}
    empty_stroke_margin_m: {ry['empty_stroke_margin_m']}""")

    except KeyboardInterrupt:
        print('\n收到 Ctrl+C，立即输出零电流释放电机！')
    finally:
        motor.close()


if __name__ == '__main__':
    main()
