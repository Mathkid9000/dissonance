import tkinter as tk
from process_overtones import load_aiff, calculate_dissonance, calculate_distance
from calculate_chord import load_dissonance_dict, load_rand_dissonance_dict
from classify_chord import color_dots
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
import numpy as np

def graph_frequencies(parent, freqs, mags, n):
    fig = Figure(figsize=(0, 0), dpi=100)
    ax = fig.add_subplot(111)

    lines = []
    for i in range(n):
        line, = ax.plot(freqs[::4], mags[::4], ls='-', color=['red', 'blue', 'green', 'black'][i])
        lines.append(line)

    # ax.plot(freqs, mags, ls='-', color='red')
    ax.set_title("Frequencies")
    ax.grid(True)

    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    return canvas, lines

def graph_dissonance(parent, freqs, mags, sliders):
    fig = Figure(figsize=(5, 2), dpi=100)
    ax = fig.add_subplot(111)
    # ax.hist(load_dissonance_dict().values(), bins=50, orientation='horizontal', color='red')

    def on_hover(event):
        if 'shift' not in event.modifiers: # only while Shift is held
            return
        hit, info = points.contains(event)
        if not hit:
            return
        ind = info['ind']  # all points within the radius: take the closest on screen
        xy = ax.transData.transform(np.column_stack(points.get_data())[ind])
        i = int(ind[np.argmin(np.hypot(xy[:, 0] - event.x, xy[:, 1] - event.y))])
        notes = [ float(n) for n in list(diss_dict.keys())[i].split(',') ]
        for s, n in zip(sliders, notes):
            s.set(n)

    diss_dict = load_dissonance_dict()
    # diss_dict2 = load_rand_dissonance_dict()
    # ax.plot(diss_dict2.values(), [ calculate_distance([ float(s) for s in k.split(',') ]) for k in diss_dict2.keys() ], marker='o', ms=2, ls='none', color='red', picker=5, alpha=0.5)
    points, = ax.plot(diss_dict.values(), [ calculate_distance([ float(s) for s in k.split(',') ]) for k in diss_dict.keys() ], marker='o', ms=2, ls='none', picker=5)
    color_dots(ax, points, diss_dict)
    fig.canvas.mpl_connect('motion_notify_event', on_hover)

    ax.set_title("Dissonance")
    ax.grid(True)
    linex = ax.axvline(calculate_dissonance(*[freqs, mags] * len(AUDIO_FREQ)), color='black', ls='-')
    liney = ax.axhline(calculate_distance(AUDIO_FREQ), color='black', ls='-')

    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    return canvas, [ linex, liney ]

## audio

SAMPLE_RATE = 44100
AUDIO_PHASE = [ 0.0, 0.0, 0.0, 0.0 ]
AUDIO_STREAM = None
AUDIO_FREQ = [ 0.0, 0.0, 0.0, 0.0 ]

## main
is_playing = False
last_selected_button = ''

def add_scrollbar(root, freqs, freq_plots, sliders, graph_canvas):
    container = tk.Frame(root)
    container.pack(fill="both", expand=True)

    canvas = tk.Canvas(container)
    scrollbar = tk.Scrollbar(container, orient="vertical", command=canvas.yview)

    scrollable_frame = tk.Frame(canvas)

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)


    dissonance_dict = load_dissonance_dict()
    sorted_dict = sorted(dissonance_dict, key=dissonance_dict.get, reverse=True)
    keys = sorted_dict[:20] + sorted_dict[-20:]

    def update_current(k):
        global AUDIO_FREQ
        AUDIO_FREQ = [ float(i) for i in k.split(',') ]
        for i, plot, slider in zip(k.split(','), freq_plots, sliders):
            plot.set_xdata(freqs[::4] * pow(2, float(i)/12))
            slider.set(float(i))
        graph_canvas.draw_idle()

    button_dict = dict()
    for i, k in enumerate(keys):
        btn = tk.Button(
            scrollable_frame, 
            text=f'{k}: {dissonance_dict[k]:.03f}', 
            command=lambda idx=k: update_current(idx)
        )
        btn.grid(row=i // 2, column=i % 2, sticky="ew", padx=10)
        button_dict[k] = btn

    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120) * 4), "units")

    canvas.bind_all("<MouseWheel>", _on_mousewheel)
    return button_dict


def main():
    freqs, mags = load_aiff()

    root = tk.Tk()
    root.title("Main Window - Graph 1")

    main_area = tk.Frame(root)
    freq_sliders = []
    freq_canvas, freq_plots = graph_frequencies(main_area, freqs, mags, len(AUDIO_FREQ))
    diss_canvas, diss_lines = graph_dissonance(main_area, freqs, mags, freq_sliders)

    # window functions
    def audio_callback(outdata, frames, time, status):
        global AUDIO_PHASE, AUDIO_FREQ
        def calc_wave(mult, idx):
            phase_increment = (2 * np.pi) / SAMPLE_RATE
            phases = AUDIO_PHASE[idx] + np.arange(frames) * phase_increment * mult

            # keep only the 20 strongest spectral peaks (local maxima)
            peaks = np.flatnonzero((mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:])) + 1
            peaks = peaks[np.argsort(mags[peaks])[-20:]]

            # mags is an 80 dB range scaled to 0-1; convert back to linear amplitude
            amps = 10 ** ((mags[peaks] - 1) * 80 / 20)

            wave = amps @ np.sin(np.outer(freqs[peaks], phases)) / amps.sum()
            wave *= 0.1
            return wave, phases[-1] + phase_increment

        next_phases = []
        wave = np.zeros((1136,), dtype=np.float32)
        for i, m in enumerate([pow(2, i/12) for i in AUDIO_FREQ]):
            base_wave, next_phase = calc_wave(m, i)
            next_phases.append(next_phase)
            wave += base_wave
        wave /= len(AUDIO_FREQ)

        outdata[:, 0] = wave.astype(np.float32)
        AUDIO_PHASE = next_phases

    def on_slide(val, idx):
        global AUDIO_FREQ, last_selected_button
        AUDIO_FREQ[idx] = float(val)
        freq_plots[idx].set_xdata(freqs[::4] * pow(2, AUDIO_FREQ[idx]/12))
        freq_canvas.draw_idle()

        if last_selected_button in button_keys:
            button_keys[last_selected_button].config(bg='white')

        last_selected_button = ','.join([ str(round(i*10) / 10) for i in AUDIO_FREQ ])
        if last_selected_button in button_keys:
            button_keys[last_selected_button].config(bg='red')

        current = calculate_dissonance(*[x for i in AUDIO_FREQ for x in (freqs * pow(2, i/12), mags)])
        current2 = calculate_distance(AUDIO_FREQ)
        diss_lines[0].set_xdata([current, current])
        diss_lines[1].set_ydata([current2, current2])
        diss_canvas.draw_idle()

    def play_audio():
        global is_playing, AUDIO_PHASE, AUDIO_STREAM
        AUDIO_PHASE = [ 0.0, 0.0, 0.0, 0.0 ]
        if is_playing:
            AUDIO_STREAM.stop()
            AUDIO_STREAM.close()
            AUDIO_STREAM = None
        else:
            AUDIO_STREAM = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                callback=audio_callback
            )
            AUDIO_STREAM.start()
        is_playing = not is_playing
        play_btn.config(text="Play" if not is_playing else "Stop")

    def on_close():
        global AUDIO_STREAM
        if AUDIO_STREAM is not None:
            AUDIO_STREAM.stop()
            AUDIO_STREAM.close()
            AUDIO_STREAM = None
        root.destroy()

    # ui
    for i, f in enumerate(AUDIO_FREQ):
        slider = tk.Scale(
            main_area,
            from_=0,
            to=12,
            resolution=0.001,
            orient=tk.HORIZONTAL,
            label=f"Horizontal Shift (Δx) ({i+1})",
            command=lambda val, idx=i: on_slide(val, idx)
        )
        slider.set(f)
        slider.pack(fill=tk.X, padx=20, pady=10)
        freq_sliders.append(slider)

    play_btn = tk.Button(main_area, text="Play", width=15, command=play_audio)
    play_btn.pack(pady=(20, 5))

    main_area.pack(side="right", fill="both", expand=True)

    sidebar = tk.Frame(root, width=270)
    button_keys = add_scrollbar(sidebar, freqs, freq_plots, freq_sliders, freq_canvas)
    sidebar.pack(side="left", fill="y")
    sidebar.pack_propagate(False)

    # btn = tk.Button(root, text="Open Second Graph Window", command=process)
    # btn.pack(pady=10)
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()