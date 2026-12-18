#!/usr/bin/env python3
"""Waveform capture from the Keysight DSOX1202A over USBTMC (/dev/usbtmc0), no VISA library needed.

usage: dsox_capture.py OUT_PREFIX [--dev /dev/usbtmc0] [--channels 1,2] [--no-plot] [--keep-stopped] [--sync-file LOG [--sync-first] [--edge-at-ms 50]]
       dsox_capture.py OUT_PREFIX --replot      (redraw OUT.png from an existing OUT.npz, no scope needed)

Takes ONE acquisition with the scope's current settings (:DIGitize), reads the full record of the channels
and writes OUT_PREFIX.npz (t [s], ch1, ch2 in the channel units, plus the settings) and OUT_PREFIX.png
(three graphs: CH1 voltage, CH2 current, power = CH1 x CH2 sample by sample).
It does not change the time base, the vertical settings or the trigger; only the waveform transfer format.
The scope is set back to RUN afterwards unless --keep-stopped is given.
--sync-file: launch log of the load generator (lines "B <burst> <unix start time>", written when a burst starts). The capture
waits for two bursts, then starts the acquisition so that the start of the next burst falls --edge-at-ms into the record
With --sync-first the capture is timed on the very first burst instead (line "P <unix time>", its planned start, which
the generator writes 3 s ahead): the first launches after the set-up, before any burst has warmed the GPU up.
(the record is the last 10 divisions before the acquisition returns; with the scope free-running that is DIG_LATENCY after the command).
Convention of this setup: CH1 = voltage (V), CH2 = current (A)."""
import argparse, os, sys, json, time, numpy as np

class Scope:
    def __init__(self, dev): self.fd = os.open(dev, os.O_RDWR)
    def w(self, c): os.write(self.fd, (c + '\n').encode())
    def q(self, c): self.w(c); return os.read(self.fd, 1 << 16).decode(errors='replace').strip()
    def block(self, c):                      # IEEE 488.2 definite-length block: #<n><n digits = length><data>\n
        self.w(c); buf = os.read(self.fd, 1 << 20)
        assert buf[:1] == b'#', buf[:20]
        nd = int(buf[1:2]); n = int(buf[2:2 + nd]); need = 2 + nd + n
        while len(buf) < need: buf += os.read(self.fd, 1 << 20)
        return buf[2 + nd:need]

def report(out, t, data, meta):
    """Statistics on stdout and OUT.png: one graph per channel, plus the power V x I when both channels are there."""
    for k, v in data.items(): print(f"{k}: n={len(v)} min={v.min():.3f} max={v.max():.3f} mean={v.mean():.3f} p-p={v.max() - v.min():.3f}")
    rows = [(k, v, f"{k} [{meta.get(k + '_unit', '')}]", c) for (k, v), c in zip(data.items(), ['tab:blue', 'tab:orange'])]
    if 'ch1' in data and 'ch2' in data:
        pw = data['ch1'] * data['ch2']; rows.append(('power', pw, 'power = CH1 x CH2 [W]', 'tab:red'))
        print(f"power (ch1*ch2): min={pw.min():.1f} max={pw.max():.1f} mean={pw.mean():.1f} W")
    if a.no_plot: return
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    labels = {'ch1': 'CH1 voltage [V]', 'ch2': 'CH2 current [A]'}
    fig, ax = plt.subplots(len(rows), 1, figsize=(12, 3.2 * len(rows)), sharex=True, squeeze=False)
    for i, (k, v, lab, c) in enumerate(rows):
        ax[i, 0].plot(t * 1e3, v, lw=0.4, color=c); ax[i, 0].set_ylabel(labels.get(k, lab)); ax[i, 0].grid(alpha=0.3)
        ax[i, 0].set_title(f"{labels.get(k, lab)}:  min {v.min():.2f}   max {v.max():.2f}   mean {v.mean():.2f}", fontsize=9, loc='left')
    ax[-1, 0].set_xlabel('time [ms]'); fig.suptitle(os.path.basename(out) + f"   dt={meta['dt'] * 1e9:.0f} ns, {len(t)} pts")
    fig.tight_layout(); fig.savefig(out + '.png', dpi=110)

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--dev', default='/dev/usbtmc0')
ap.add_argument('--channels', default='1,2'); ap.add_argument('--no-plot', action='store_true'); ap.add_argument('--keep-stopped', action='store_true')
ap.add_argument('--sync-file'); ap.add_argument('--sync-first', action='store_true'); ap.add_argument('--edge-at-ms', type=float, default=50.0); ap.add_argument('--sync-timeout', type=float, default=60.0)
ap.add_argument('--replot', action='store_true', help='no capture: read OUT.npz again and rewrite OUT.png and the statistics')
a = ap.parse_args(); chans = [int(c) for c in a.channels.split(',')]
if a.replot:
    z = np.load(a.out + '.npz'); report(a.out, z['t'], {k: z[k] for k in ('ch1', 'ch2') if k in z}, json.loads(str(z['meta']))); sys.exit(0)
s = Scope(a.dev); s.w('*CLS'); meta = {'idn': s.q('*IDN?')}
for k, c in [('tscale', ':TIM:SCAL?'), ('tpos', ':TIM:POS?'), ('srate', ':ACQ:SRAT?'), ('acq_type', ':ACQ:TYPE?'), ('trig_sweep', ':TRIG:SWE?'),
             ('trig_src', ':TRIG:EDGE:SOUR?'), ('trig_level', ':TRIG:EDGE:LEV?')]: meta[k] = s.q(c)
for ch in chans:
    for k in ['SCAL', 'OFFS', 'PROB', 'UNIT', 'COUP', 'BWL']: meta[f'ch{ch}_{k.lower()}'] = s.q(f':CHAN{ch}:{k}?')
if a.sync_file:
    DIG_LATENCY = 0.100                          # measured: :DIGitize returns 0.30 s after the command at 20 ms/div, the record is the last 0.20 s
    lat = DIG_LATENCY; t_stop = time.time() + a.sync_timeout
    while True:
        F = [l.split() for l in open(a.sync_file)] if os.path.exists(a.sync_file) else []; B = [float(l[2]) for l in F if len(l) == 3 and l[0] == 'B']
        P = [float(l[1]) for l in F if len(l) == 2 and l[0] == 'P']
        if a.sync_first:
            if P:
                nxt = P[0]; go = nxt - a.edge_at_ms * 1e-3 - lat; B = []
                if go - time.time() > 0.02: break
                print('sync: the first burst has already started'); sys.exit(2)
        elif len(B) >= 2:
            per = B[-1] - B[-2]; nxt = B[-1] + per; go = nxt - a.edge_at_ms * 1e-3 - lat
            if go - time.time() > 0.02: break
        if time.time() > t_stop: print('sync: no usable burst start in', a.sync_file); sys.exit(2)
        time.sleep(0.02)
    time.sleep(max(0.0, go - time.time())); meta['sync_expected_start'] = nxt; meta['sync_burst'] = len(B)
meta['host_dig_start'] = time.time()            # host clock around the acquisition: places the record on the NVML time axis
s.w(':DIG ' + ','.join(f'CHAN{c}' for c in chans)); s.q('*OPC?')
meta['host_dig_end'] = time.time()              # the record ends shortly before this (USB round trip, a few ms)
data = {}
for ch in chans:
    s.w(f':WAV:SOUR CHAN{ch}'); s.w(':WAV:FORM WORD'); s.w(':WAV:BYT LSBF'); s.w(':WAV:UNS 0'); s.w(':WAV:POIN:MODE RAW'); s.w(':WAV:POIN MAX')
    p = s.q(':WAV:PRE?').split(','); xinc, xorg, xref, yinc, yorg, yref = (float(x) for x in p[4:10])
    raw = np.frombuffer(s.block(':WAV:DATA?'), dtype='<i2')
    data[f'ch{ch}'] = ((raw - yref) * yinc + yorg).astype(np.float32)
    t = (np.arange(len(raw)) - xref) * xinc + xorg
meta['err'] = s.q(':SYST:ERR?'); meta['dt'] = xinc; meta['points'] = len(t)
if not a.keep_stopped: s.w(':RUN')
np.savez_compressed(a.out + '.npz', t=t, meta=json.dumps(meta), **data)
print(json.dumps(meta))
report(a.out, t, data, meta)
