import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from mpl_toolkits.mplot3d import Axes3D
import tkinter as tk
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.patches as mpatches


import io
import numpy as np
from PIL import Image
import imageio
from matplotlib.backends.backend_agg import FigureCanvasAgg
import os
from matplotlib import transforms as mtransforms
from matplotlib.ticker import ScalarFormatter
from matplotlib.lines import Line2D


class Visualizer3D:
    def __init__(self, env_dims, figsize=(15, 12)):
        self.env_dims = env_dims
        self.figsize = figsize

        self.colors = ['green', 'red', 'black']
        self.cmap = ListedColormap(self.colors)
        self.norm_012 = Normalize(vmin=0, vmax=2)

        root = tk.Tk(); root.withdraw()
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        dpi = 100
        fig_w_in = (sw / 1.5) / dpi /3*4
        fig_h_in = (sh / 1.5) / dpi /3*4

        self._frames = []
        self._frame_dpi = dpi
        self._axis_frames = {
            'env3d': [],
            'belief': [],
            'scores': [],
            'fer': [],
            'info': [],
            'suppress': [],
            'base_scores': [],
            'fcr': [],
        }
        self._axis_target_shape = {}

        self.fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=dpi)

        self.ax3d = self.fig.add_subplot(2, 4, 1, projection='3d')
        self.ax_belief = self.fig.add_subplot(2, 4, 2)
        self.ax_scores = self.fig.add_subplot(2, 4, 3)
        self.ax_fer = self.fig.add_subplot(2, 4, 4)

        self.ax_info = self.fig.add_subplot(2, 4, 5)
        self.ax_supp = self.fig.add_subplot(2, 4, 6)
        self.ax_base_scores = self.fig.add_subplot(2, 4, 7)
        self.ax_fcr = self.fig.add_subplot(2, 4, 8)

        self.titles = [
            'Environment State (3D)',
            'Team Belief',
            'LLM-enhanced Scores',
            'FER',
            'Information Gain',
            'Suppression Gain',
            'Base Scores',
            'FCR'       
        ]


        plt.ion()
        self.fig.subplots_adjust(left=0.05, right=0.95, bottom=0.06, top=0.90, wspace=0.80, hspace=0.25)
        self.suptitle = self.fig.suptitle('', y=0.98)

        for ax in [self.ax_belief, self.ax_info, self.ax_supp, self.ax_scores, self.ax_base_scores]:
            ax.set_title(ax.get_title(), pad=2)
            ax.xaxis.labelpad = 2
            ax.yaxis.labelpad = 2
            ax.tick_params(pad=1)

        self.im_belief = None
        self.im_info = None
        self.im_supp = None
        self.im_scores = None
        self.im_base_scores = None


        self._fer_scatter = None
        self._fer_line = None
        self._fcr_scatter = None
        self._fcr_line = None

        nrows, ncols = self.env_dims
        zero_img = np.zeros((nrows, ncols))
        self.im_belief = self.ax_belief.imshow(zero_img, cmap=self.cmap, vmin=0, vmax=2, origin='lower', interpolation='nearest')
        self.ax_belief.set_title(self.titles[1]); self.ax_belief.set_xlabel('X'); self.ax_belief.set_ylabel('Y')
        self.im_info = self.ax_info.imshow(zero_img, cmap='viridis', origin='lower', interpolation='nearest')
        self.ax_info.set_title(self.titles[4]); self.ax_info.set_xlabel('X'); self.ax_info.set_ylabel('Y')
        self.im_supp = self.ax_supp.imshow(zero_img, cmap='plasma', origin='lower', interpolation='nearest')
        self.ax_supp.set_title(self.titles[5]); self.ax_supp.set_xlabel('X'); self.ax_supp.set_ylabel('Y')
        self.im_scores = self.ax_scores.imshow(zero_img, cmap='gray', origin='lower', interpolation='nearest')
        self.im_scores.set_clim(vmin=0.0, vmax=100.0)
        self.ax_scores.set_title(self.titles[2]); self.ax_scores.set_xlabel('X'); self.ax_scores.set_ylabel('Y')
        self.im_base_scores = self.ax_base_scores.imshow(zero_img, cmap='gray', origin='lower', interpolation='nearest')
        self.im_base_scores.set_clim(vmin=0.0, vmax=100.0)
        self.ax_base_scores.set_title(self.titles[6]); self.ax_base_scores.set_xlabel('X'); self.ax_base_scores.set_ylabel('Y')

        self.ax_fer.set_title(self.titles[3]); self.ax_fer.set_xlabel('Step'); self.ax_fer.set_ylabel('FER'); 
        self.ax_fcr.set_title(self.titles[7]); self.ax_fcr.set_xlabel('Step'); self.ax_fcr.set_ylabel('FCR'); 
        self.ax_fer.set_box_aspect(1)
        self.ax_fcr.set_box_aspect(1)

        self.show_legends = True
        self.show_colorbars = True

        if self.show_legends:
            self.belief_handles = [
                mpatches.Patch(facecolor='green', label='Healthy'),
                mpatches.Patch(facecolor='red',   label='On Fire'),
                mpatches.Patch(facecolor='black', label='Burnt'),
            ]
            self.ax_belief.legend(handles=self.belief_handles,
                                  loc='upper right', framealpha=0.6, fontsize=3)

        if self.show_colorbars:
            divider2 = make_axes_locatable(self.ax_info)
            cax2 = divider2.append_axes("right", size="3.5%", pad=0.025)
            self.cb_info = self.fig.colorbar(self.im_info, cax=cax2)
            self.cb_info.ax.yaxis.set_offset_position('right')
            self.cb_info.ax.yaxis.get_offset_text().set_x(20)


            divider3 = make_axes_locatable(self.ax_supp)
            cax3 = divider3.append_axes("right", size="3.5%", pad=0.025)
            self.cb_supp = self.fig.colorbar(self.im_supp, cax=cax3)
            self.cb_supp.ax.yaxis.set_offset_position('right')
            self.cb_supp.ax.yaxis.get_offset_text().set_x(20)

            divider_scores = make_axes_locatable(self.ax_scores)
            cax_scores = divider_scores.append_axes("right", size="3.5%", pad=0.025)
            self.cb_scores = self.fig.colorbar(self.im_scores, cax=cax_scores)
            self.cb_scores.set_ticks([0, 25, 50, 75, 100])

            divider_base_scores = make_axes_locatable(self.ax_base_scores)
            cax_base_scores = divider_base_scores.append_axes("right", size="3.5%", pad=0.025)
            self.cb_base_scores = self.fig.colorbar(self.im_base_scores, cax=cax_base_scores)
            self.cb_base_scores.set_ticks([0, 25, 50, 75, 100])

            divider_fer = make_axes_locatable(self.ax_fer)
            cax_fer = divider_fer.append_axes("right", size="3.5%", pad=0.025)
            cax_fer.set_visible(False)

            divider_fcr = make_axes_locatable(self.ax_fcr)
            cax_fcr = divider_fcr.append_axes("right", size="3.5%", pad=0.025)
            cax_fcr.set_visible(False)

        self._llm_target_artists = []
        self._scores_overlay_artists = []
        self._base_scores_overlay_artists = []


    def capture_frame(self):
        canvas = self.fig.canvas
        if not isinstance(canvas, FigureCanvasAgg):
            canvas = FigureCanvasAgg(self.fig)
            canvas.draw()
        else:
            canvas.draw()
        renderer = canvas.get_renderer()

        full = np.asarray(canvas.buffer_rgba()).copy()
        self._frames.append(full)

        axes_map = {
            'env3d': self.ax3d,
            'belief': self.ax_belief,
            'scores': self.ax_scores,
            'fer': self.ax_fer,
            'info': self.ax_info,
            'suppress': self.ax_supp,
            'base_scores': self.ax_base_scores,
            'fcr': self.ax_fcr,
        }

        colorbar_axes = {'scores', 'info', 'suppress', 'base_scores'}
        for key, ax in axes_map.items():
            bbox = ax.get_tightbbox(renderer)
            if key in colorbar_axes:
                bbox = bbox.expanded(1.15, 1.08)
                bbox = mtransforms.Bbox.from_extents(
                bbox.x0, bbox.y0,
                bbox.x1 + 100,
                bbox.y1
            )
            else:
                bbox = bbox.expanded(1.05, 1.08)
            region = canvas.copy_from_bbox(bbox)
            rgba = np.asarray(region, dtype=np.uint8)

            if key not in self._axis_target_shape:
                self._axis_target_shape[key] = rgba.shape[:2]
            else:
                h, w = self._axis_target_shape[key]
                if rgba.shape[:2] != (h, w):
                    rgba = np.array(
                        Image.fromarray(rgba).resize(
                            (w, h), resample=Image.BILINEAR
                        ),
                        copy=False
                    )
            self._axis_frames[key].append(rgba.copy())
            
    def save_gif_from_cache(self, rusults_dir='wildfire_replay.gif', fps=1):
        if not self._frames:
            print("[GIF Saver] no cache, skip GIF saving")
        else:
            if rusults_dir is not None:
                os.makedirs(rusults_dir, exist_ok=True)
            filename = os.path.join(rusults_dir, 'wildfire_simulation.gif')
            imageio.mimsave(filename, self._frames, format='GIF', duration=1.0 / fps)
            print(f"\n[GIF Saver] Overview GIF saved.")
            self._frames.clear()

        if rusults_dir is not None:
            os.makedirs(rusults_dir, exist_ok=True)
            for key, frames in self._axis_frames.items():
                if not frames:
                    continue
                axis_file = os.path.join(rusults_dir, f"{key}.gif")
                scaled_frames = []
                scale = 2
                for frame in frames:
                    enlarged = np.array(
                        Image.fromarray(frame).resize(
                            (frame.shape[1]*scale, frame.shape[0]*scale),
                            resample=Image.NEAREST
                        )
                    )
                    scaled_frames.append(enlarged)
                imageio.mimsave(axis_file, scaled_frames, format='GIF', duration=1.0 / fps)
                print(f"[GIF Saver] Sub GIF saved: {key}")
                frames.clear()


    def plot_scores_2d(self, scores):
        if scores is None:
            return
        arr = np.asarray(scores, dtype=float)
        if arr.ndim != 2 or arr.shape != self.env_dims:
            return

        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return

        if vmax > vmin:
            norm01 = (arr - vmin) / (vmax - vmin)
            display = np.power(norm01, 0.4) * 100.0
        else:
            display = np.zeros_like(arr)

        self.im_scores.set_data(display)
        self.im_scores.set_clim(vmin=0.0, vmax=100.0)
        if self.cb_scores is not None:
            self.cb_scores.set_ticks([0, 25, 50, 75, 100])

    def plot_base_scores_2d(self, base_scores):
        if base_scores is None:
            return
        arr = np.asarray(base_scores, dtype=float)
        if arr.ndim != 2 or arr.shape != self.env_dims:
            return

        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return

        if vmax > vmin:
            norm01 = (arr - vmin) / (vmax - vmin)
            display = np.power(norm01, 0.4) * 100.0
        else:
            display = np.zeros_like(arr)

        self.im_base_scores.set_data(display)
        self.im_base_scores.set_clim(vmin=0.0, vmax=100.0)
        if self.cb_base_scores is not None:
            self.cb_base_scores.set_ticks([0, 25, 50, 75, 100])
            
    def plot_environment_state_3d(self, env_state):
        ax = self.ax3d
        ax.clear()

        nrows, ncols = env_state.shape
        x = np.arange(ncols)
        y = np.arange(nrows)
        X, Y = np.meshgrid(x, y)
        Z = np.full_like(X,0.0, dtype=float)

        facecolors = self.cmap(self.norm_012(env_state))

        surf = ax.plot_surface(X, Y, Z,
                            rstride=1, cstride=1,
                            facecolors=facecolors,
                            shade=False,
                            linewidth=0, antialiased=False,
                            alpha=0.80)
        try:
            surf.set_zorder(0)
            surf.set_alpha(0.3)
        except:
            pass

        ax.set_xlim(-0.5, ncols - 0.5)
        ax.set_ylim(-0.5, nrows - 0.5)
        ax.set_zlim(0.0, 3.0)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(self.titles[0], x=0.6)

        ax.view_init(elev=58, azim=-60)

    def draw_quadcopter_3d(self, ax, x, y, z, scale=0.4):
        ax.scatter(x, y, z,
                   c='blue', s=25,
                   edgecolors='none',
                   alpha=1.0,
                   depthshade=False,
                   zorder=4)

        prop_positions = [
            (-scale*0.6, -scale*0.3),
            ( scale*0.6, -scale*0.3),
            (-scale*0.6,  scale*0.3),
            ( scale*0.6,  scale*0.3),
        ]
        prop_radius = max(0.12, scale * 0.18)
        prop_size = (prop_radius * 72)

        for dx, dy in prop_positions:
            px, py, pz = x + dx, y + dy, z
            ax.scatter(px, py, pz,
                       c='white', s=prop_size,
                       edgecolors='none',
                       alpha=0.95,
                       depthshade=False,
                       zorder=3)
            ax.plot([x, px], [y, py], [z, pz],
                    color='blue',
                    linewidth=0.8,
                    alpha=0.8,
                    zorder=2)

        ax.scatter(x, y, 0.0,
                   c='gray', s=10, alpha=0.5,
                   depthshade=False, zorder=1)

    def plot_robots_3d(self, robots, env_state):
        ax = self.ax3d
        for rid, robot in robots.items():
            r, c = robot.position
            x, y = c, r
            z = 1.5
            self.draw_quadcopter_3d(ax, x, y, z, scale=0.4)

            if hasattr(robot, 'camera'):
                vr = (robot.camera.image_size - 1) // 2
                theta = np.linspace(0, 2*np.pi, 100)
                ax.plot(x + vr*np.cos(theta), y + vr*np.sin(theta), 0.01,
                        'b--', alpha=0.25, linewidth=0.8, zorder=1)
            if hasattr(robot, 'extinguisher'):
                sr = (robot.extinguisher.suppress_size - 1) // 2
                theta = np.linspace(0, 2*np.pi, 100)
                ax.plot(x + sr*np.cos(theta), y + sr*np.sin(theta), 0.01,
                        color='orange', alpha=0.25, linewidth=0.8, zorder=1)

    def plot_belief_2d(self, team_belief):
        if team_belief is None:
            return
        nrows, ncols = self.env_dims
        belief_state = np.zeros((nrows, ncols))
        for (r, c), b in team_belief.items():
            belief_state[r, c] = np.argmax(b)
        self.im_belief.set_data(belief_state)

    def plot_info_2d(self, info_gain):
        if info_gain is None:
            return
        arr = np.asarray(info_gain)
        if arr.ndim != 2 or arr.shape != self.env_dims:
            return
        self.im_info.set_data(arr)
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmax = vmin + 1e-6
        self.im_info.set_clim(vmin=vmin, vmax=vmax)
        self.cb_info.ax.yaxis.set_offset_position('right')
        offset = self.cb_info.ax.yaxis.get_offset_text()
        offset.set_x(2.8)
        offset.set_y(-0.02)

    def plot_supp_2d(self, suppress_gain):
        if suppress_gain is None:
            return
        arr = np.asarray(suppress_gain)
        if arr.ndim != 2 or arr.shape != self.env_dims:
            return
        self.im_supp.set_data(arr)
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmax = vmin + 1e-6
        self.im_supp.set_clim(vmin=vmin, vmax=vmax)
        self.cb_supp.ax.yaxis.set_offset_position('right')
        offset = self.cb_supp.ax.yaxis.get_offset_text()
        offset.set_x(2.8)
        offset.set_y(-0.02)

    def update_visualization_3d(self, env_state, robots,
                                info_gain=None, suppress_gain=None,
                                team_belief=None,
                                step=0, coverage=0, accuracy=0, healthy=0, onfire=0, burnt=0,
                                llm_targets=None,
                                scores=None,
                                enhanced_scores=None,
                                is_llm_mode=False,
                                base_scores=None,
                                fer_history=None, fcr_history=None,
                                safety_zones=None,
                                export_pdf=False,
                                export_pdf_root=None,
                                export_pdf_interval=1,
                                export_pdf_dpi=300,
                                export_pdf_steps=None,
                                export_pdf_pad_inches=0.08):
        if not hasattr(self, "_scores_overlay_artists"):
            self._scores_overlay_artists = []
        for a in self._scores_overlay_artists:
            try: a.remove()
            except: pass
        self._scores_overlay_artists = []

        if not hasattr(self, "_llm_target_artists"):
            self._llm_target_artists = []
        for a in self._llm_target_artists:
            try: a.remove()
            except: pass
        self._llm_target_artists = []

        if not hasattr(self, "_base_scores_overlay_artists"):
            self._base_scores_overlay_artists = []
        for a in self._base_scores_overlay_artists:
            try: a.remove()
            except: pass
        self._base_scores_overlay_artists = []

        self.plot_environment_state_3d(env_state)
        zone_handles = []
        if safety_zones:
            def _norm_rect(mn, mx):
                r1, c1 = int(mn[0]), int(mn[1])
                r2, c2 = int(mx[0]), int(mx[1])
                r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
                c_lo, c_hi = (c1, c2) if c1 <= c2 else (c2, c1)
                return r_lo, r_hi, c_lo, c_hi

            try:
                yaml_mod = __import__("yaml")
                default_color = "cyan"
                default_lw = 2.0
                for idx, item in enumerate(safety_zones):
                    z = item
                    if isinstance(z, str):
                        try:
                            z = yaml_mod.safe_load(z)
                        except Exception:
                            z = None
                    if not isinstance(z, dict):
                        continue
                    zmin = z.get("min_row_col", None)
                    zmax = z.get("max_row_col", None)
                    if zmin is None or zmax is None:
                        continue
                    name = str(z.get("name", f"zone{idx}"))
                    color = str(z.get("color", default_color))
                    lw = float(z.get("lw", default_lw))
                    r_lo, r_hi, c_lo, c_hi = _norm_rect(zmin, zmax)
                    xs = [c_lo, c_hi, c_hi, c_lo, c_lo]
                    ys = [r_lo, r_lo, r_hi, r_hi, r_lo]
                    zs = [0.12] * len(xs)
                    self.ax3d.plot(xs, ys, zs, color=color, linewidth=lw, linestyle="--", zorder=20)
                    zone_handles.append(Line2D([0], [0], color=color, linestyle="--", linewidth=lw, label=f"SafetyZone:{name}"))
            except Exception:
                zone_handles = []
        self.plot_robots_3d(robots, env_state)
        if self.show_legends:
            env_handles = [
                mpatches.Patch(facecolor='green', label='Healthy'),
                mpatches.Patch(facecolor='red',   label='On Fire'),
                mpatches.Patch(facecolor='black', label='Burnt'),
            ]
            if zone_handles:
                env_handles.extend(zone_handles)
            self.ax3d.legend(
                handles=env_handles,
                loc="upper left",
                bbox_to_anchor=(0.85, 1.0),
                borderaxespad=0.0,
                framealpha=0.6,
                fontsize=3
            )

        display_scores = enhanced_scores
        self.plot_scores_2d(display_scores)
        if display_scores is not None and robots:
            for rid, robot in robots.items():
                r, c = robot.position
                pt = self.ax_scores.scatter(c, r, s=24, c='white', edgecolors='black', linewidths=0.6, zorder=3)
                self._scores_overlay_artists.append(pt)

                if hasattr(robot, 'plan') and robot.plan:
                    nr, nc = robot.plan[0]
                    nxt = self.ax_scores.scatter(nc, nr, marker='^', s=30, c='yellow', edgecolors='black', linewidths=0.6, zorder=4)
                    ln, = self.ax_scores.plot([c, nc], [r, nr], color='yellow', linewidth=0.8, alpha=0.8, zorder=3)
                    self._scores_overlay_artists.extend([nxt, ln])
        
        base_scores = base_scores
        self.plot_base_scores_2d(base_scores)
        if base_scores is not None and robots:
            for rid, robot in robots.items():
                r, c = robot.position
                pt = self.ax_base_scores.scatter(c, r, s=24, c='white', edgecolors='black', linewidths=0.6, zorder=3)
                self._base_scores_overlay_artists.append(pt)

                if hasattr(robot, 'plan') and robot.plan:
                    nr, nc = robot.plan[0]
                    nxt = self.ax_base_scores.scatter(nc, nr, marker='^', s=30, c='yellow', edgecolors='black', linewidths=0.6, zorder=4)
                    ln, = self.ax_base_scores.plot([c, nc], [r, nr], color='yellow', linewidth=0.8, alpha=0.8, zorder=3)
                    self._base_scores_overlay_artists.extend([nxt, ln])

        self.plot_belief_2d(team_belief)
        self.plot_info_2d(info_gain)
        self.plot_supp_2d(suppress_gain)

        stats = f'step: {step} | cov: {coverage:.3f} acc: {accuracy:.3f} healthy: {healthy:.3f} onfire: {onfire:.3f} burnt: {burnt:.3f}'
        self.suptitle.set_text(f'Wildfire Simulation (3D) - {stats}')

        if llm_targets:
            xs = [c for r,c in llm_targets]
            ys = [r for r,c in llm_targets]
            zs = [0.15]*len(xs)
            sc = self.ax3d.scatter(xs, ys, zs, marker='*', c='blue', s=28, linewidths=1.5, zorder=2)
            self._llm_target_artists.append(sc)
        if llm_targets:
            for r, c in llm_targets:
                x, y, z = c, r, 0.20
                d = 0.25
                l1, = self.ax3d.plot([x-d, x+d], [y, y], [z, z],
                                    color='yellow', linewidth=2.0, zorder=12, solid_capstyle='round', clip_on=False)
                l2, = self.ax3d.plot([x, x], [y-d, y+d], [z, z],
                                    color='black',  linewidth=3.0, zorder=11, solid_capstyle='round', clip_on=False)
                self._llm_target_artists.extend([l1, l2])

        nrows, ncols = env_state.shape
        ax = self.ax3d
        ax.set_xlim(-0.5, ncols - 0.5)
        ax.set_ylim(-0.5, nrows - 0.5)
        ax.set_zlim(0.0, 3.0)

        plt.draw()

        if fer_history is not None and len(fer_history) > 0:
            xs = np.arange(len(fer_history))
            ys = np.asarray(fer_history, dtype=float)
            self.ax_fer.cla()
            self.ax_fer.set_title('FER'); self.ax_fer.set_xlabel('Step'); self.ax_fer.set_ylabel('FER'); 
            self._fer_scatter = self.ax_fer.scatter(xs, ys, s=10, c='tab:red')
            self._fer_line, = self.ax_fer.plot(xs, ys, color='tab:red', linewidth=0.8, alpha=0.9)

        if fcr_history is not None and len(fcr_history) > 0:
            xs = np.arange(len(fcr_history))
            ys = np.asarray(fcr_history, dtype=float)
            self.ax_fcr.cla()
            self.ax_fcr.set_title('FCR'); self.ax_fcr.set_xlabel('Step'); self.ax_fcr.set_ylabel('FCR'); 
            self._fcr_scatter = self.ax_fcr.scatter(xs, ys, s=10, c='tab:blue')
            self._fcr_line, = self.ax_fcr.plot(xs, ys, color='tab:blue', linewidth=0.8, alpha=0.9)

        if getattr(self, "show_visualization", True):
            plt.pause(0.01)
        else:
            try:
                self.fig.canvas.draw()
            except Exception:
                pass
        if getattr(self, 'recording', False):
            self.capture_frame()

        try:
            if export_pdf and export_pdf_root:
                interval = int(export_pdf_interval) if export_pdf_interval is not None else 1
                interval = max(1, interval)
                s = int(step) if step is not None else 0
                steps_set = export_pdf_steps if isinstance(export_pdf_steps, (set, frozenset)) else (set(export_pdf_steps) if isinstance(export_pdf_steps, (list, tuple)) else None)
                if steps_set is not None:
                    if s in steps_set:
                        self._export_step_pdfs_pdf(s, export_pdf_root, int(export_pdf_dpi) if export_pdf_dpi is not None else 300, float(export_pdf_pad_inches) if export_pdf_pad_inches is not None else 0.08)
                else:
                    if (s % interval) == 0:
                        self._export_step_pdfs_pdf(s, export_pdf_root, int(export_pdf_dpi) if export_pdf_dpi is not None else 300, float(export_pdf_pad_inches) if export_pdf_pad_inches is not None else 0.08)
        except Exception:
            pass

    def _export_step_pdfs_pdf(self, step: int, export_root: str, dpi: int = 300, pad_inches: float = 0.08) -> None:
        try:
            import os
            step_i = int(step)
        except Exception:
            step_i = 0
        step_name = f"step_{step_i:04d}.pdf"

        if not export_root:
            return
        os.makedirs(export_root, exist_ok=True)

        try:
            self.fig.canvas.draw()
            renderer = self.fig.canvas.get_renderer()
        except Exception:
            return

        def _save_full():
            out_dir = os.path.join(export_root, "wildfire_simulation")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, step_name)
            self.fig.savefig(out_path, bbox_inches="tight", pad_inches=pad_inches, dpi=dpi)

        def _save_ax(ax, name: str, extra_axes=None):
            out_dir = os.path.join(export_root, str(name))
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, step_name)
            try:
                from matplotlib.transforms import Bbox
            except Exception:
                Bbox = None

            bxs = []
            axes_list = [ax]
            if extra_axes:
                try:
                    axes_list.extend([a for a in extra_axes if a is not None])
                except Exception:
                    pass
            for a in axes_list:
                if a is None:
                    continue
                bb = None
                try:
                    bb = a.get_tightbbox(renderer)
                except Exception:
                    try:
                        bb = a.get_window_extent(renderer)
                    except Exception:
                        bb = None
                if bb is not None:
                    bxs.append(bb)

            bbox = None
            if bxs and (Bbox is not None):
                try:
                    bbox = Bbox.union(bxs).transformed(self.fig.dpi_scale_trans.inverted())
                except Exception:
                    bbox = None
            if bbox is None:
                return
            try:
                from matplotlib.transforms import Bbox
                p = float(pad_inches)
                bbox = Bbox.from_extents(bbox.x0 - p, bbox.y0 - p, bbox.x1 + p, bbox.y1 + p)
            except Exception:
                pass
            self.fig.savefig(out_path, bbox_inches=bbox, dpi=dpi)

        _save_full()
        axes_map = {
            "env3d": getattr(self, "ax3d", None),
            "belief": getattr(self, "ax_belief", None),
            "scores": getattr(self, "ax_scores", None),
            "fer": getattr(self, "ax_fer", None),
            "info": getattr(self, "ax_info", None),
            "suppress": getattr(self, "ax_supp", None),
            "base_scores": getattr(self, "ax_base_scores", None),
            "fcr": getattr(self, "ax_fcr", None),
        }
        cb_axes = {
            "scores": getattr(getattr(self, "cb_scores", None), "ax", None),
            "info": getattr(getattr(self, "cb_info", None), "ax", None),
            "suppress": getattr(getattr(self, "cb_supp", None), "ax", None),
            "base_scores": getattr(getattr(self, "cb_base_scores", None), "ax", None),
        }
        for name, ax in axes_map.items():
            if ax is None:
                continue
            extra = None
            if name in cb_axes and cb_axes.get(name) is not None:
                extra = [cb_axes.get(name)]
            _save_ax(ax, name, extra_axes=extra)

    def show(self):
        plt.ioff()
        plt.show()

    def close(self):
        plt.close(self.fig)
