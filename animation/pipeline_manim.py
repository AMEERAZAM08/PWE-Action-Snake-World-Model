"""Manim explainer: how the Snake world-model pipeline was built from scratch."""

from manim import *


BG = "#101218"
PANEL = "#181c24"
TEXT = "#e8edf5"
MUTED = "#93a0b5"
ACCENT = "#7ddea0"
WARN = "#f0c14b"
HEAD = "#f0dc46"
BODY = "#32b450"
FOOD = "#dc3232"
EMPTY = "#121216"


def title_block(kicker: str, title: str) -> VGroup:
    k = Text(kicker, font_size=22, color=ACCENT)
    t = Text(title, font_size=36, color=TEXT)
    g = VGroup(k, t).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    g.to_edge(UP, buff=0.35).to_edge(LEFT, buff=0.55)
    return g


def bullet_list(lines: list[str]) -> VGroup:
    items = VGroup(*[Text(line, font_size=24, color=MUTED) for line in lines])
    items.arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    return items


def snake_board(scale: float = 0.28) -> VGroup:
    cells = VGroup()
    for r in range(10):
        for c in range(10):
            sq = Square(side_length=scale, stroke_width=0.6, stroke_color="#2a3140")
            sq.set_fill(EMPTY, opacity=1)
            sq.move_to(RIGHT * c * scale + DOWN * r * scale)
            cells.add(sq)
    cells.move_to(ORIGIN)

    def paint(r, c, color):
        cells[r * 10 + c].set_fill(color, opacity=1)

    paint(5, 7, FOOD)
    paint(5, 4, HEAD)
    paint(5, 3, BODY)
    paint(5, 2, BODY)
    return cells


class PipelineFromScratch(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.scene_title()
        self.scene_simulator()
        self.scene_renderer()
        self.scene_data()
        self.scene_windows()
        self.scene_logits()
        self.scene_models()
        self.scene_eval()
        self.scene_mpc()
        self.scene_viewer()
        self.scene_done()

    def clear_scene(self):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.4)

    def scene_title(self):
        head = Text("PWE-Action Snake World Model", font_size=40, color=TEXT)
        sub = Text("How the pipeline was built from scratch", font_size=28, color=ACCENT)
        note = Text("Simulator → data → logits model → MPC → viewer", font_size=22, color=MUTED)
        group = VGroup(head, sub, note).arrange(DOWN, buff=0.28)
        self.play(FadeIn(head, shift=UP * 0.2))
        self.play(FadeIn(sub), FadeIn(note))
        self.wait(1.4)
        self.clear_scene()

    def scene_simulator(self):
        header = title_block("Step 1", "Write the Snake simulator")
        board = snake_board().scale(0.95).to_edge(RIGHT, buff=0.7)
        bullets = bullet_list(
            [
                "10×10 board, length-3 snake, one food cell",
                "Actions: left, straight, right",
                "Eat: score +1 and grow",
                "Collision ends the episode",
                "Food respawns in a random free cell",
            ]
        ).next_to(header, DOWN, aligned_edge=LEFT, buff=0.45)
        self.play(FadeIn(header), FadeIn(board))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in bullets], lag_ratio=0.15))
        self.wait(1.6)
        self.clear_scene()

    def scene_renderer(self):
        header = title_block("Step 2", "Render 80×80 RGB frames")
        board = snake_board(0.34).to_edge(RIGHT, buff=0.8)
        caption = Text("Each cell becomes an 8×8 color block", font_size=24, color=MUTED)
        bullets = bullet_list(
            [
                "The model sees pixels, not the Python game object",
                "Yellow head, green body, red food",
                "The real score stays inside the simulator",
            ]
        ).next_to(header, DOWN, aligned_edge=LEFT, buff=0.45)
        caption.next_to(board, DOWN, buff=0.25)
        self.play(FadeIn(header), FadeIn(board), FadeIn(caption))
        self.play(LaggedStart(*[FadeIn(b) for b in bullets], lag_ratio=0.18))
        self.wait(1.5)
        self.clear_scene()

    def scene_data(self):
        header = title_block("Step 3", "Collect mixed episodes")
        bullets = bullet_list(
            [
                "Policies: random, food-seeking, survival",
                "Collection may read the true board",
                "Training later sees only frames and actions",
                "Mac: train 200, val 40, test 40, stress 16",
                "Train set: 11,405 transitions",
            ]
        ).next_to(header, DOWN, aligned_edge=LEFT, buff=0.4)
        bars = VGroup()
        specs = [("Train", 200, ACCENT), ("Val", 40, WARN), ("Test", 40, WARN), ("Stress", 16, FOOD)]
        for name, n, color in specs:
            label = Text(f"{name}  {n}", font_size=22, color=TEXT)
            track = RoundedRectangle(width=4.2, height=0.28, corner_radius=0.08, color="#2a3140")
            fill = RoundedRectangle(width=max(0.25, 4.2 * n / 200), height=0.28, corner_radius=0.08, color=color)
            fill.set_fill(color, opacity=1).set_stroke(width=0)
            fill.align_to(track, LEFT)
            row = VGroup(label, VGroup(track, fill)).arrange(RIGHT, buff=0.25)
            bars.add(row)
        bars.arrange(DOWN, aligned_edge=LEFT, buff=0.22).to_edge(RIGHT, buff=0.6)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(b) for b in bullets], lag_ratio=0.12))
        self.play(LaggedStart(*[FadeIn(b, shift=LEFT * 0.2) for b in bars], lag_ratio=0.15))
        self.wait(1.5)
        self.clear_scene()

    def scene_windows(self):
        header = title_block("Step 4", "Cut episodes into training windows")
        frames = VGroup()
        for i in range(6):
            box = RoundedRectangle(width=1.15, height=1.15, corner_radius=0.08, color=ACCENT if i < 4 else WARN)
            lab = Text("ctx" if i < 4 else "next", font_size=18, color=TEXT)
            frames.add(VGroup(box, lab))
        frames.arrange(RIGHT, buff=0.18).shift(DOWN * 0.3)
        note = Text("4 context frames  →  predict the next boards", font_size=24, color=MUTED)
        note.next_to(frames, DOWN, buff=0.4)
        extra = Text("Stage 1: horizon 1     Stage 2: horizon 4     rare eat/collision steps oversampled", font_size=20, color=MUTED)
        extra.next_to(note, DOWN, buff=0.25)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.15) for f in frames], lag_ratio=0.12))
        self.play(FadeIn(note), FadeIn(extra))
        self.wait(1.6)
        self.clear_scene()

    def scene_logits(self):
        header = title_block("Step 5", "The model outputs logits, not pixels")
        left = Text("80×80 RGB in", font_size=24, color=TEXT)
        mid = Text("100 × 5 logits", font_size=28, color=ACCENT)
        right = Text("board, then pixels", font_size=24, color=TEXT)
        row = VGroup(left, mid, right).arrange(RIGHT, buff=0.7).shift(UP * 0.2)
        arrows = VGroup(
            Arrow(left.get_right(), mid.get_left(), buff=0.15, color=MUTED),
            Arrow(mid.get_right(), right.get_left(), buff=0.15, color=MUTED),
        )
        detail = bullet_list(
            [
                "Each cell scores empty, head, body, food, obstacle",
                "Event heads predict P(food) and P(collision)",
                "The viewer paints RGB only after the board is decoded",
            ]
        ).next_to(row, DOWN, buff=0.55)
        self.play(FadeIn(header), FadeIn(left))
        self.play(GrowArrow(arrows[0]), FadeIn(mid))
        self.play(GrowArrow(arrows[1]), FadeIn(right))
        self.play(LaggedStart(*[FadeIn(b) for b in detail], lag_ratio=0.15))
        self.wait(1.6)
        self.clear_scene()

    def scene_models(self):
        header = title_block("Step 6", "Train copy-last, CNN+GRU, and PWE-Action")
        cards = VGroup()
        specs = [
            ("Copy last", "Repeats the last frame\nHead error stays near 1"),
            ("CNN + GRU", "Keeps a 10×10 map\n1.92M parameters"),
            ("PWE-Action", "16 slots bound back\nonto 100 spatial tokens"),
        ]
        for name, body in specs:
            box = RoundedRectangle(width=3.6, height=2.1, corner_radius=0.12, color="#2a3140")
            box.set_fill(PANEL, opacity=1)
            t = Text(name, font_size=24, color=ACCENT)
            b = Text(body, font_size=18, color=MUTED)
            card = VGroup(box, VGroup(t, b).arrange(DOWN, buff=0.18)).move_to(box.get_center())
            cards.add(card)
        cards.arrange(RIGHT, buff=0.28).shift(DOWN * 0.25)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.18))
        self.wait(1.8)
        self.clear_scene()

    def scene_eval(self):
        header = title_block("Step 7", "One-step prediction must beat copy-last")
        rows = [
            ("Model", "Cell acc", "Head error", "Food recall"),
            ("Copy last", "0.970", "0.994", "0.00"),
            ("CNN + GRU", "0.993", "0.000", "1.00"),
            ("PWE-Action", "0.992", "0.000", "1.00"),
        ]
        table = VGroup()
        for i, row in enumerate(rows):
            color = ACCENT if i == 0 else TEXT
            line = VGroup(*[Text(cell, font_size=24, color=color) for cell in row])
            line.arrange(RIGHT, buff=0.7)
            table.add(line)
        table.arrange(DOWN, aligned_edge=LEFT, buff=0.28).shift(DOWN * 0.15)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(r) for r in table], lag_ratio=0.18))
        self.wait(1.8)
        self.clear_scene()

    def scene_mpc(self):
        header = title_block("Step 8", "MPC means Model Predictive Control")
        explain = bullet_list(
            [
                "The world model only predicts the next board",
                "MPC uses those predictions to choose the move",
                "Imagine 32 sequences, horizon 4 on Mac",
                "Score = predicted food − predicted collision",
                "Play only the first action, then repeat",
            ]
        ).next_to(header, DOWN, aligned_edge=LEFT, buff=0.4)
        seqs = VGroup()
        labels = [
            "straight → straight → left → straight",
            "left → straight → straight → right",
            "right → right → straight → left",
        ]
        for i, text in enumerate(labels):
            chip = Text(text, font_size=20, color=WARN if i == 1 else MUTED)
            seqs.add(chip)
        seqs.arrange(DOWN, aligned_edge=LEFT, buff=0.18).to_edge(RIGHT, buff=0.45).shift(DOWN * 0.4)
        pick = Text("Best sequence: play LEFT", font_size=24, color=ACCENT)
        pick.next_to(seqs, DOWN, buff=0.3)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(b) for b in explain], lag_ratio=0.12))
        self.play(LaggedStart(*[FadeIn(s) for s in seqs], lag_ratio=0.2))
        self.play(FadeIn(pick))
        self.wait(2.0)
        self.clear_scene()

    def scene_viewer(self):
        header = title_block("Step 9", "Watch real play against imagination")
        left = snake_board(0.26)
        right = snake_board(0.26)
        pair = VGroup(left, right).arrange(RIGHT, buff=0.8).shift(DOWN * 0.35)
        caps = VGroup(
            Text("Real simulator", font_size=22, color=TEXT).next_to(left, UP, buff=0.18),
            Text("Model imagination", font_size=22, color=ACCENT).next_to(right, UP, buff=0.18),
        )
        note = Text("Imagination starts from model logits, then the board is cleaned and drawn", font_size=20, color=MUTED)
        note.to_edge(DOWN, buff=0.35)
        self.play(FadeIn(header), FadeIn(pair), FadeIn(caps), FadeIn(note))
        self.wait(1.8)
        self.clear_scene()

    def scene_done(self):
        head = Text("The full path, from zero to play", font_size=36, color=TEXT)
        path = Text("Simulator → renderer → episodes → windows → models → eval → MPC → viewer", font_size=22, color=ACCENT)
        cmds = Text("python run.py --config configs/mac.json pipeline", font_size=22, color=MUTED)
        group = VGroup(head, path, cmds).arrange(DOWN, buff=0.35)
        self.play(FadeIn(head), FadeIn(path), FadeIn(cmds))
        self.wait(2.0)
