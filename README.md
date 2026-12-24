# PWE-Action Snake World Model

<video src="pipeline.mp4" controls width="100%"></video>

[Watch the pipeline video](pipeline.mp4)

Self-contained proof of concept from `PWE_Action_Snake_World_Model.docx`.

This folder does not depend on `GNM` or any other project. The Snake simulator, renderer, dataset, world models, training loop, evaluation, planner, and inference viewer all live here.

## What this process is

A **world model** learns to predict the next Snake frame from the current image and an action. It does not choose the action by itself.

A **policy** chooses the action. In this project the policies are Manual, Random, Exact planner, and MPC.

**MPC** means **Model Predictive Control**. It is the policy that uses the world model to choose the next Snake action. The world model itself only predicts: given the current frames and an action, what is the next board, and what are `P(food)` and `P(collision)`? MPC turns those predictions into a move.

On each step MPC:

1. Encodes the recent frames.
2. Imagines 32 short action sequences, horizon 4 on the Mac config.
3. Rolls each sequence forward with the model.
4. Scores a sequence by predicted food minus predicted collision.
5. Plays only the **first** action of the best sequence.
6. Repeats on the next real frame.

MPC is planning by imagination. The real score still comes from the simulator. The exact planner uses the true game rules. Random and Manual do not use the model to choose the action.

The real score stays in the simulator. The model only estimates probabilities.

## Game

| Item | Definition |
| --- | --- |
| Board | 10×10 grid |
| Frame | 80×80 RGB image, 8×8 pixels per cell |
| Actions | relative: `0` turn left, `1` straight, `2` turn right |
| Context | last 4 frames and the actions that produced them |
| Food | one red cell; collecting it adds 1 to the real score |
| Collision | wall or body; episode ends, training penalty `-1`, real score unchanged |
| Food respawn | after an eat, food appears in a random free cell |
| Episode length | `max_steps` in the config; Mac uses 80 |

Food respawn cannot be read from past pixels. The model is scored on spawn likelihood, not on matching the exact new food cell.

True score `S` and predicted score `Ŝ`:

- food collected → `S ← S + 1`
- each non-terminal step → `Ŝ ← Ŝ + P(food)`
- collision → `S` unchanged, episode stops

## Models

All models are registered in `snakewm/models/__init__.py` and built by `build_model(name, cfg)`. Shared decoder and event heads live in `snakewm/models/common.py`. Layer-level architecture is in [Model architecture](#model-architecture).

Mac shape used by every image model:

- input frames: `[B, 4, 3, 80, 80]`
- past actions: `[B, 4]`
- latent board tokens: `[B, 100, 128]`
- output grid logits: `[B, 100, 5]` for empty, head, body, food, obstacle

### Which model is used where

| Name | File | Params | Trained on Mac | Used by |
| --- | --- | --- | --- | --- |
| `pwe` | `snakewm/models/pwe_action.py` | 1,572,322 | yes, `outputs/mac/pwe/ckpt.pt` | default train/eval/play/UI model; pipeline MPC; routing |
| `cnn_gru` | `snakewm/models/cnn_gru.py` | 1,920,514 | yes, `outputs/mac/cnn_gru/ckpt.pt` | train/eval/play; viewer Model dropdown |
| `copy_last` | `snakewm/models/copy_last.py` | 0 | saved, not trained, `outputs/mac/copy_last/ckpt.pt` | sanity baseline for eval, play, and the viewer |
| `privileged` | `snakewm/models/privileged.py` | 1,049,826 | not in the Mac run | CLI train/eval only; needs the true grid, not RGB |
| `action_blind` | `snakewm/models/copy_last.py` | 1,920,514 | not in the Mac run | CLI train/eval control; CNN+GRU with the action zeroed |

The Mac pipeline trains `copy_last`, `cnn_gru`, and `pwe`. The viewer can load only `pwe`, `cnn_gru`, and `copy_last`. `python run.py ui` starts with `pwe` unless `--model` is set. Routing always loads `pwe`.

### Where checkpoints are loaded

| Command | Model source |
| --- | --- |
| `python run.py train --model <name>` | builds `<name>` and writes `outputs/<config>/<name>/ckpt.pt` |
| `python run.py eval --model <name>` | loads that checkpoint |
| `python run.py play --policy mpc --model <name>` | loads that checkpoint and uses it inside MPC |
| `python run.py play --policy random` or `exact` | no world model; the simulator chooses or receives the action |
| `python run.py route` | loads `outputs/<config>/pwe/ckpt.pt` |
| `python run.py ui --model <name>` | loads `pwe`, `cnn_gru`, or `copy_last` into the viewer |

## Model architecture

Every learned world model has the same job: encode a short history of frames and actions into a latent board, then imagine one step under a chosen action. The model returns logits. The viewer paints RGB from the decoded board.

Mac hyperparameters used by the image models:

| Item | Value |
| --- | --- |
| Context frames | 4 |
| Embedding width | 128 |
| Attention heads | 4 |
| Grid / patches | 10×10 = 100 cells |
| Patch size | 8 pixels |
| PWE slots | 16 |
| Slot competition | `false` on Mac |

### Shared input and output

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `frames` | `[B, 4, 3, 80, 80]` | last 4 RGB frames |
| `past_actions` | `[B, 4]` | action that produced each context frame; index 0 is a dummy straight |
| `action` | `[B]` | action being imagined |
| latent | `[B, 100, 128]` | one spatial token per board cell |
| `grid_logits` | `[B, 100, 5]` | empty, head, body, food, obstacle for each cell |

`past_actions[:, 0]` is a dummy. From the second context frame onward, the encoder adds the embedding of the action that produced that frame.

After `imagine_step(latent, action)`, a learned model returns:

| Output | Meaning |
| --- | --- |
| `grid_logits` | next cell type for each of the 100 cells |
| `food_logit` | `P(food)` |
| `collision_logit` | `P(collision)` |
| `stop_logit` | `P(stop)` |
| `value` | predicted return |
| `uncertainty` | softplus uncertainty |
| `spawn_logits` | 100-way food respawn scores |

`GridDecoder` reads one spatial token per cell: LayerNorm, then a linear map from 128 to 5 cell types. `EventHeads` pools the 100 tokens with a learned query, adds the action embedding, and predicts the event scores. Spawn is used after an eat; on other steps the spawn loss is ignored.

Display RGB is built later by mixing cell probabilities with the Snake palette and repeating each cell as an 8×8 block. The model output stays a logits matrix; painting is a separate render step.

### Shared one-step contract

```mermaid
flowchart LR
  frames[4 frames + past actions] --> encode[encode]
  encode --> latent[100 spatial tokens x 128]
  latent --> imagine[imagine_step]
  action[chosen action] --> imagine
  imagine --> nextLatent[next latent]
  nextLatent --> decoder[GridDecoder]
  nextLatent --> heads[EventHeads]
  decoder --> board["grid logits 100 x 5"]
  heads --> events["P food, P collision, spawn, value"]
```

### PWE-Action (`pwe`) — 1,572,322 params

This is the main model. File: `snakewm/models/pwe_action.py`.

```mermaid
flowchart TD
  rgb[80x80 RGB frame] --> patch["PatchEmbed 8x8 conv: 100 tokens x 128"]
  patch --> posTime[Add position and time embeddings]
  posTime --> actAdd[Add past-action embedding after frame 1]
  actAdd --> slots["16 slots, 2 Perceiver layers read patches"]
  slots --> gate[Sigmoid gate into persistent slot memory]
  gate --> readout[2 readout layers refresh slots from last patches]
  readout --> bind[2 bind layers: patches attend to slots]
  bind --> latent[Encoder output: 100 x 128]
  latent --> dyn["SpatialDynamics: 10x10 residual convs + action"]
  chosen[Chosen action] --> dyn
  dyn --> nextLatent[Next latent]
  nextLatent --> decoder[GridDecoder]
  nextLatent --> heads[EventHeads]
```

Encoder, in order:

1. `PatchEmbed` applies `Conv2d(3, 128, kernel=8, stride=8)`. One 8×8 patch is one board cell, so each 80×80 frame becomes `[B, 100, 128]`. Learned position embeddings and a time embedding for that context index are added.
2. For context frames 1…3, the past-action embedding is added to every token.
3. `SlotMemory` starts from 16 learned slots. Two `PerceiverLayer` blocks let the slots attend to the current patches: LayerNorm, cross-attention with 4 heads, residual, then a 2× MLP.
4. An optional competition term is present in the code. The Mac config sets `slot_competition` to `false`, and encoding uses the perceiver update and gate only.
5. A sigmoid gate mixes the slot proposal with the previous memory: `memory ← (1 − g) · memory + g · proposal`. That gate is what makes the slots persistent across the 4 frames.
6. After the last frame, two readout layers refresh the slots from the latest patches. Two bind layers then let the patches attend to those slots. The encoder returns the bound spatial tokens `[B, 100, 128]`.
7. Binding is required for this game. Slot-only compression kept a compact memory and lost the head cell. Spatial tokens keep one feature per cell, so the later decoder can place the head.

Dynamics, in order:

1. `SpatialDynamics` reshapes the 100 tokens to a `[B, 128, 10, 10]` map.
2. The chosen action is embedded, projected, and added to every cell.
3. Three 3×3 convolutions with GELU run as a residual block, so a cell can update from its neighbors. Head motion is local on a 10×10 board.
4. The map is flattened back to 100 tokens and LayerNorm is applied.
5. `GridDecoder` and `EventHeads` read that next latent.

PWE parameter split:

| Part | Params | Role |
| --- | --- | --- |
| Encoder patch embed | 38,016 | RGB patches, position, time |
| Encoder slot memory | 831,360 | 16 slots, readout, bind, gate |
| Encoder action embed | 384 | past actions during encoding |
| Dynamics action embed | 384 | chosen action at imagine time |
| Spatial dynamics | 459,520 | local 10×10 residual convs |
| Grid decoder | 162,681 | cell-type logits |
| Event heads | 79,977 | food, collision, stop, value, spawn |

An EMA copy of the encoder is the training target. `n_params()` counts only the online trainable weights, so the EMA copy is excluded. Inference encodes with the online encoder.

The config field `n_dynamics_blocks` is stored as 4, but the current `SpatialDynamics` always uses the three local convolutions above.

### CNN + GRU (`cnn_gru`) — 1,920,514 params

This is the image baseline. File: `snakewm/models/cnn_gru.py`. It keeps a 10×10 map for the whole context window, then uses the same kind of local dynamics and the same heads.

```mermaid
flowchart TD
  rgb[80x80 RGB frame] --> cnn["FrameCNN: 80 to 40 to 20 to 10"]
  cnn --> map["10x10 feature map x 128"]
  map --> gru[ConvGRU over 4 context frames]
  past[Past action after frame 1] --> gru
  gru --> latent[Latent tokens 100 x 128]
  latent --> dyn[SpatialDynamics]
  chosen[Chosen action] --> dyn
  dyn --> nextLatent[Next latent]
  nextLatent --> decoder[GridDecoder]
  nextLatent --> heads[EventHeads]
```

1. `FrameCNN` encodes one frame with five conv layers: 80×80 → 80 → 40 → 20 → 10×10, ending at width 128. The three stride-2 layers downsample to the board grid so head, body, and food positions survive encoding.
2. A convolutional GRU starts from zeros and rolls the 4 maps forward. After the first frame, the past-action embedding is added to the CNN features. The GRU uses 3×3 gates, so temporal mixing stays local.
3. `SpatialDynamics` applies the chosen action with the same three residual 3×3 convolutions as PWE. This copy has no final LayerNorm.
4. The same `GridDecoder` and `EventHeads` produce the board and event scores.
5. EMA copies of the CNN and GRU are the training targets.

CNN + GRU parameter split:

| Part | Params | Role |
| --- | --- | --- |
| Frame CNN | 333,088 | 80×80 RGB to 10×10 map |
| ConvGRU | 885,120 | temporal memory on the 10×10 map |
| Action embed | 384 | past and chosen actions |
| Spatial dynamics | 459,264 | local next-step update |
| Grid decoder | 162,681 | cell-type logits |
| Event heads | 79,977 | food, collision, stop, value, spawn |

### Copy last (`copy_last`) — 0 params

This baseline has no learned weights. `encode` returns the last RGB frame. `imagine_step` splits that frame into 8×8 cells, averages each cell, and picks the nearest Snake palette color. The copied board is returned as logits. Food, collision, and stop logits are fixed at `-4`, so those probabilities stay near 0. The action is ignored.

Copy-last is the check a useful model must beat. If the snake moves, copy-last keeps the old head cell.

### Privileged (`privileged`) — 1,049,826 params

This diagnostic reads the true 10×10 grid and skips RGB. Cell types are embedded, a learned position embedding is added, two transformer blocks encode the board, the chosen action is added, and two more transformer blocks predict the next state. The same decoder and event heads are used. The viewer does not load this model.

### Action blind (`action_blind`) — 1,920,514 params

This wraps `cnn_gru` and replaces every action embedding with zeros. The architecture is otherwise identical to CNN + GRU. It is a control: the action-conditioned models should use the turn command.

### Training architecture

Training is two stages in `snakewm/train.py` and `snakewm/losses.py`.

1. Stage 1 rolls the model 1 step. Mac uses 1,500 steps.
2. Stage 2 rolls 4 steps. Mac uses 1,000 steps, with scheduled sampling 0.3: sometimes the next encode uses the model's own latent.
3. The encoder is also trained to reconstruct the current board from the latent, so the latent keeps the unique head and food cells.
4. The imagined latent is matched to the EMA encoder of the next real window.
5. Board, food, collision, value, spawn, and a weak RGB reconstruction loss are applied on valid horizon steps. Empty cells are down-weighted; head and food cells are up-weighted.
6. After each optimizer step, the EMA encoder is updated with decay 0.99.

Inference and the viewer use `encode` then `imagine_step` on the trained checkpoint.

## Model flow charts

### End-to-end process

```mermaid
flowchart LR
  sim[Snake simulator] --> frames[80x80 RGB frames]
  frames --> data[Train / val / test episodes]
  data --> train[Train world model]
  train --> ckpt[Checkpoint]
  ckpt --> eval[One-step and multi-step eval]
  ckpt --> mpc[MPC play]
  ckpt --> ui[Inference viewer]
  mpc --> score[Real score stays in simulator]
  ui --> score
```

### Which model is used

```mermaid
flowchart TD
  cmd{Command or viewer} --> trainCmd[train / eval]
  cmd --> playCmd[play --policy mpc]
  cmd --> basePlay[play random or exact]
  cmd --> routeCmd[route]
  cmd --> uiCmd[ui viewer]
  trainCmd --> anyModel[pwe, cnn_gru, copy_last, privileged, action_blind]
  playCmd --> imageModel[chosen image or baseline model]
  basePlay --> noModel[no world model]
  routeCmd --> pweOnly[pwe only]
  uiCmd --> uiModels[pwe, cnn_gru, copy_last]
```

### Shared one-step prediction

```mermaid
flowchart LR
  frames[4 context frames] --> encode[model.encode]
  past[past actions] --> encode
  encode --> latent[latent board tokens]
  action[chosen action] --> imagine[model.imagine_step]
  latent --> imagine
  imagine --> grid[next grid logits]
  imagine --> events[P food, P collision, P stop, value, spawn]
```

### PWE-Action

```mermaid
flowchart TD
  rgb[80x80 frame] --> patch[PatchEmbed: 100 tokens x 128]
  patch --> addAct[Add past action after frame 1]
  addAct --> slots[16 persistent slots read patches]
  slots --> gate[Gate into slot memory]
  gate --> bind[Bind slots back onto 100 spatial tokens]
  bind --> latent[Encoder output: 100 x 128]
  latent --> dyn[SpatialDynamics on 10x10 map]
  chosen[Chosen action] --> dyn
  dyn --> nextLatent[Next latent]
  nextLatent --> decoder[GridDecoder: 100 cells x 5 types]
  nextLatent --> heads[EventHeads]
```

### CNN + GRU

```mermaid
flowchart TD
  rgb[80x80 frame] --> cnn[FrameCNN: 10x10 map x 128]
  cnn --> gru[ConvGRU over 4 context frames]
  past[Past actions] --> gru
  gru --> latent[Latent map tokens]
  latent --> dyn[SpatialDynamics]
  chosen[Chosen action] --> dyn
  dyn --> nextLatent[Next latent]
  nextLatent --> decoder[GridDecoder]
  nextLatent --> heads[EventHeads]
```

### Copy last

```mermaid
flowchart LR
  last[Last RGB frame] --> decode[Nearest-palette cell decode]
  action[Action ignored] --> decode
  decode --> board[Copied board]
  decode --> low[Food / collision / stop logits = -4]
```

### Privileged

```mermaid
flowchart TD
  grid[True 10x10 grid] --> embed[Cell embedding + position]
  embed --> enc[2 transformer blocks]
  enc --> add[Add action embedding]
  chosen[Chosen action] --> add
  add --> dyn[2 transformer blocks]
  dyn --> decoder[GridDecoder]
  dyn --> heads[EventHeads]
```

### Action blind

```mermaid
flowchart LR
  frames[Context frames] --> cnn[CNN + GRU encoder]
  realAct[Real action] --> zero[Replace action with zeros]
  cnn --> dyn[CNN + GRU dynamics]
  zero --> dyn
  dyn --> out[Board and event predictions]
```

### MPC chooses the next action

```mermaid
flowchart TD
  hist[Recent frames and actions] --> encode[Encode current latent]
  encode --> cands[32 candidate action sequences, horizon 4]
  cands --> roll[Imagine each step with the world model]
  roll --> score["Score += P(food) - P(collision)"]
  score --> best[Pick highest scoring sequence]
  best --> first[Play only the first action]
```

### Viewer closed-loop step

```mermaid
flowchart TD
  policy[Policy chooses action] --> imagine[Model imagines next board]
  imagine --> legal[Legalize board]
  legal --> settle[Settle snake and food]
  settle --> real[Simulator steps with the same action]
  real --> eat{Ate food?}
  eat -->|yes| align[Show post-eat snake and real respawn cell]
  eat -->|no| show[Show settled imagined board]
  align --> next[Push real frame; next step starts here]
  show --> next
```

## Pipeline

1. Simulate seeded Snake episodes and render 80×80 frames.
2. Collect mixed random / food-seeking / survival episodes.
3. Train action-conditioned world models from images.
4. Roll the learned dynamics forward.
5. Plan with receding-horizon MPC using predicted food and collision probabilities.
6. Compare against copy-last, CNN+GRU, privileged dynamics, and the exact simulator planner.

## Data creation

Data is generated by the simulator, not by the learned model. Code is in `snakewm/dataset.py`, `snakewm/policies.py`, and `snakewm/env.py`.

```bash
python run.py --config configs/mac.json generate
```

`pipeline` also runs this step first.

### How one episode is made

```mermaid
flowchart TD
  seed[Seeded SnakeEnv reset] --> start[Length-3 snake, one food cell, 80x80 frame]
  start --> policy[Collection policy picks left / straight / right]
  policy --> step[Simulator applies Snake rules]
  step --> save[Save frame, grid, action, food, collision, reward, score]
  save --> done{Collision or max_steps?}
  done -->|no| policy
  done -->|yes| episode[One finished episode]
```

1. Reset a seeded `SnakeEnv`. The snake starts length 3 near the center. Food is placed in a random free cell.
2. A collection policy chooses the action. These policies may read the true board. The world model never sees that privileged state during training; it only sees RGB frames and actions.
3. The simulator moves the snake, handles eat / collision / food respawn, and renders the next 80×80 frame.
4. Repeat until collision or `max_steps`.
5. Store the whole episode, including discounted returns with `gamma`.

### Collection policies

| Policy | What it does |
| --- | --- |
| `random` | Uniform random turn |
| `food` | Tries each action, keeps non-colliding moves, picks the one closest to food |
| `survival` | Prefers the move with the most reachable free space, with a food bonus; 25% of the time it falls back to food-seeking |

Mac mix for train / val / test: random 0.40, food 0.35, survival 0.25.  
Stress mix: random 0.70, food 0.15, survival 0.15. Stress also adds one extra obstacle.

### Splits and seeds

| Split | Seed range | Mac episodes | Obstacles |
| --- | --- | --- | --- |
| train | 0 … | 200 | 0 |
| val | 10000 … | 40 | 0 |
| test | 20000 … | 40 | 0 |
| stress | 30000 … | 16 | 1 |

Viewer and play checks start at seed `20000`, the same range as the test split.

Current Mac files:

| Split | Episodes | Transitions | Policies in the saved set |
| --- | --- | --- | --- |
| `data/mac/train` | 200 | 11,405 | food 71, survival 52, random 77 |
| `data/mac/val` | 40 | 1,921 | survival 10, random 20, food 10 |
| `data/mac/test` | 40 | 2,436 | survival 13, random 13, food 14 |
| `data/mac/stress` | 16 | 400 | random 14, survival 1, food 1 |

Each split is written as `data/<config>/<split>.npz` plus a `.json` index with `episode_id`, `seed`, `policy`, and `length`.

### What is stored per episode

| Field | Shape / meaning |
| --- | --- |
| `frames` | `[T+1, 80, 80, 3]` RGB frames, including the start frame |
| `grids` | `[T+1, 10, 10]` cell labels: empty, head, body, food, obstacle |
| `actions` | `[T]` chosen turns |
| `food`, `collision` | event flags for each step |
| `reward` | `+1` eat, `-1` collision, else `0` |
| `terminated`, `truncated` | collision end vs max-steps end |
| `score` | real score after each step |
| `returns` | discounted future reward |

The model is trained from images. Grids are kept for labels, metrics, spawn targets, and the privileged baseline.

### Training windows

Training does not feed whole episodes at once. `WindowSampler` cuts windows:

- context: last 4 frames and the actions that produced them
- future horizon: 1 step in stage 1, 4 steps in stage 2 on Mac
- if the window starts before frame 0, the first frame is repeated
- after the episode ends, later horizon steps are masked out of the loss
- about 1/4 of each training batch is drawn from food or collision steps, so rare events are seen more often

Spawn labels are filled only on eat steps: the target is the new food cell on the next grid. Other steps ignore the spawn loss.

## Setup

Use a Python environment with PyTorch. On this machine:

```bash
conda activate jepa-testing
cd /Users/ameerazam/Documents/exp-things/snake_worlds_models
```

The spec targets one RTX 4090. This Mac has 18 GB and runs the same code on MPS.

| Config | Use |
| --- | --- |
| `configs/debug.json` | tiny smoke run |
| `configs/mac.json` | Mac run: batch 8, 200 train episodes, 1500 + 1000 train steps |
| `configs/poc.json` | larger 4090-oriented scale |

Default CLI config is `configs/mac.json`.

## Run the process

```bash
python run.py test
python run.py --config configs/mac.json pipeline
```

Individual stages:

```bash
python run.py --config configs/mac.json generate
python run.py --config configs/mac.json train --model pwe
python run.py --config configs/mac.json train --model cnn_gru
python run.py --config configs/mac.json eval --model pwe
python run.py --config configs/mac.json play --policy mpc --model pwe
python run.py --config configs/mac.json play --policy mpc --model cnn_gru
python run.py --config configs/mac.json play --policy random
python run.py --config configs/mac.json play --policy exact
python run.py --config configs/mac.json route
```

4090-scale run:

```bash
python run.py --config configs/poc.json pipeline
```

## Inference viewer

```bash
python run.py --config configs/mac.json ui --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

The viewer shows the real simulator next to the model imagination, the current-step metrics, an optional 8-step open-loop strip, and the step log.

### Controls

| Control | Meaning |
| --- | --- |
| Model | `PWE-Action`, `CNN + GRU`, or `Copy last` |
| Seed | episode seed; play checks start at `20000` |
| Policy | who chooses the next action |
| Reset | start the seed again |
| Imagine 8 steps | open-loop rollout from the current history |
| Autoplay | step automatically until Stop or the episode ends |
| Turn left / Straight / Turn right | manual actions; arrow keys also work |

### Policies

| Policy | Who acts | Uses the model? |
| --- | --- | --- |
| Manual | the buttons or arrow keys | only to imagine the next frame |
| Random | uniform random turn | only to imagine the next frame |
| Exact planner | path search on the real board | only to imagine the next frame |
| MPC | model imagination over candidate action sequences | yes, both to choose the action and to imagine the next frame |

The world model answers: given this image and this action, what is the next board, and what are `P(food)` and `P(collision)`?

**MPC** means **Model Predictive Control**. It answers: which action should be played next? It encodes the recent frames, imagines 32 short action sequences of horizon 4, rolls each sequence forward with the model, scores predicted food minus predicted collision, and plays only the first action of the best sequence. Then it repeats on the next real frame. The real score still comes from the simulator.

### Autoplay

Autoplay plays the game without button presses.

- Default policy is MPC.
- If Policy is Manual, Autoplay switches it to MPC, because Manual has no action unless a button is pressed.
- Autoplay waits for each step to finish, then starts the next one.
- It stops when the episode ends or when Stop is pressed.
- Reset stops Autoplay.

### Eat and the next frame

Closed-loop play keeps positions consistent across an eat:

1. The model predicts the next board from the current image and action.
2. The imagined snake is rebuilt from the previous body and the predicted head.
3. If the snake did not eat, food stays on the previous free cell.
4. If the snake ate, the real simulator grows the snake once and respawns food.
5. The displayed imagined board uses that post-eat snake. The next frame starts from this post-eat state.

Copy-last cannot do this, because it never moves the head onto the food.

The new food cell after an eat can still differ between the real board and a pure model spawn, because respawn is random. The closed-loop viewer places the displayed food on the real respawn cell so the next frame continues from one shared board. Open-loop imagination still uses the model's own spawn.

### Step metrics

| Metric | Meaning |
| --- | --- |
| Action | left, straight, or right |
| P(food) | model probability that this action collects food |
| P(collision) | model probability that this action ends the episode |
| Head error | Manhattan distance between predicted head and real head |
| Cell accuracy | fraction of 100 cells whose type matches the real board |
| True score | simulator score |
| Predicted score | running sum of `P(food)` |

## Mac results

These numbers are from the trained `configs/mac.json` run in `outputs/mac/`.

One-step test prediction:

| Model | Cell accuracy | Head error | Food recall | Collision recall |
| --- | --- | --- | --- | --- |
| copy-last | 0.970 | 0.994 | 0.00 | 0.00 |
| CNN + GRU | 0.993 | 0.000 | 1.00 | 1.00 |
| PWE-Action | 0.992 | 0.000 | 1.00 | 1.00 |

Closed-loop play on the Mac config:

| Policy | Avg food | Avg survival |
| --- | --- | --- |
| Random | 0.33 | 19.3 |
| Exact planner | 11.08 | 80 |
| PWE MPC, 12-episode pipeline | 0.92 | 63 |
| CNN + GRU MPC, later 4-episode check | 4.00 | 80 |
| Copy-last MPC | 0.00 | 80 |

One-step boards are the main dynamics check: both learned models beat copy-last on head error, food, and collision. Longer open-loop rollouts drift. PWE one-step prediction works; PWE MPC still collects less food than CNN + GRU MPC or the exact planner.

Playthrough GIFs:

- `outputs/mac/cnn_gru/autoplay.gif`
- `outputs/mac/pwe/autoplay.gif`

## Layout

```
snakewm/env.py          simulator and rules
snakewm/render.py       80x80 RGB renderer
snakewm/dataset.py      episode generation and windows
snakewm/models/         copy-last, CNN+GRU, privileged, PWE-Action
snakewm/train.py        staged training
snakewm/evaluate.py     board / event metrics
snakewm/plan.py         MPC, random, exact planner
snakewm/infer.py        interactive inference session
snakewm/ui_server.py    local viewer server
snakewm/routing.py      matched-budget token routing
ui/                     inference viewer
```

Data goes to `data/`. Checkpoints, metrics, previews, and GIFs go to `outputs/`.

## Milestones

- V1: simulator tests, one-step prediction vs copy-last
- V2: persistent slots, multi-step latent rollouts, food/collision heads, stochastic respawn
- V3: batched MPC vs random and the exact planner
- V4: routing comparison at a matched token budget

A successful Snake run is a controlled demonstration, not evidence of general physical understanding.
