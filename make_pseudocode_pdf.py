"""Build docs/porter_vdn_pseudocode.pdf: pseudocode for PorterEnv, VDN training and fault evaluation."""

import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

INK, INK2, RULE, BOX, ACCENT = (colors.HexColor(c) for c in
                                ("#0b0b0b", "#52514e", "#d9d8d3", "#f5f4f0", "#2a78d6"))

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19,
                    leading=23, textColor=INK, alignment=TA_LEFT, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontName="Helvetica", fontSize=10,
                     leading=14, textColor=INK2, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                    leading=16, textColor=INK, spaceBefore=12, spaceAfter=6, keepWithNext=1)
BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5,
                      leading=13.5, textColor=INK, spaceAfter=6)
CAP = ParagraphStyle("CAP", parent=BODY, fontName="Helvetica-Bold", fontSize=9.5,
                     textColor=ACCENT, spaceAfter=3, spaceBefore=4)
CODE = ParagraphStyle("CODE", fontName="Courier", fontSize=8.1, leading=10.1, textColor=INK)
CELL = ParagraphStyle("CELL", parent=BODY, fontSize=8.8, leading=11.5, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")


def algo(title, code):
    pre = Preformatted(code.strip("\n"), CODE)
    t = Table([[pre]], colWidths=[7.0 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BOX),
                           ("BOX", (0, 0), (-1, -1), 0.6, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return KeepTogether([Paragraph(title, CAP), t, Spacer(1, 8)])


def table(rows, widths):
    data = [[Paragraph(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


ENV_RESET = r"""
CONSTANTS
  N_ROWS = 5                      # rows 0..4; row 0 = goal row, row 4 = start row
  ACTIONS = {STAY=0, UP=1, DOWN=2, GRAB=3, DROP=4}
  DELTA(UP) = -1 ;  DELTA(DOWN) = +1
  STEP_REWARD = -1 ;  DELIVERY_BONUS = +10

procedure RESET(bag_row0 in {1..4})
  row_A <- 4 ;  row_B <- 4          # A walks lane 0, B walks lane 1 (never change lane)
  grip_A <- 0 ; grip_B <- 0
  bag <- bag_row0
  t <- 0
  return OBSERVATIONS()

function STATE()
  return (row_A, row_B, bag, grip_A, grip_B)
"""

ENV_STEP = r"""
procedure STEP(a_A, a_B)
  # 1. joint carry is decided with the grips held BEFORE this step
  joint_carry <- grip_A = 1 and grip_B = 1 and a_A = a_B and a_A in {UP, DOWN}

  if joint_carry then
      new_bag <- bag + DELTA(a_A)
      if 0 <= new_bag <= 4 then                 # against a wall nothing moves
          bag <- new_bag
          row_A <- new_bag ; row_B <- new_bag   # both keep holding
      end if
  else                                          # each agent acts on its own
      for each agent i in {A, B} do
          if a_i in {UP, DOWN} then
              if 0 <= row_i + DELTA(a_i) <= 4 then
                  row_i <- row_i + DELTA(a_i)
                  grip_i <- 0                    # walk-off rule: moving lets go
              end if                             # wall: nothing, holder keeps handle
          else if a_i = GRAB and row_i = bag then
              grip_i <- 1                        # GRAB elsewhere / while holding: no effect
          else if a_i = DROP then
              grip_i <- 0                        # DROP while not holding: no effect
          end if                                 # STAY: nothing
      end for
  end if

  # 2. time, reward, termination
  t <- t + 1
  delivered  <- (bag = 0)
  terminated <- delivered
  truncated  <- (not delivered) and t >= horizon          # horizon = 30
  reward     <- STEP_REWARD + (DELIVERY_BONUS if terminated else 0)   # -1, or +9 on delivery
  return OBSERVATIONS(), reward, terminated, truncated
"""

ENV_OBS = r"""
function OBSERVATIONS()                # returns a (2 x obs_dim) array: row 0 = A, row 1 = B
  for each agent i, with partner j do
    o <- zeros(obs_dim)
    o[0..4]   <- onehot(row_i)
    o[5]      <- grip_i
    if obs_mode = "full" then                          # obs_dim = 17, no clock
        o[6..10]  <- onehot(row_j)
        o[11]     <- grip_j
        o[12..16] <- onehot(bag)
    else                                               # "partial": obs_dim = 5+1+H+3+1 = 40
        o[6..35]  <- onehot(min(t, H-1))               # clock
        o[36]     <- 1 if bag = row_i - 1              # bag one row above (toward goal)
        o[37]     <- 1 if bag = row_i                  # bag on own row
        o[38]     <- 1 if bag = row_i + 1              # bag one row below
        o[39]     <- 1 if row_j = row_i and row_i != bag   # partner visible (bag blocks view)
    end if
    obs[i] <- o
  end for
  return obs
"""

VDN_NET = r"""
NETWORK (parameters shared by A and B)
  Q_theta(o_i, id_i) = MLP( concat(o_i, onehot(id_i)) )      # id_i in {A, B}
  MLP: Linear(obs_dim + 2, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 5)

VALUE DECOMPOSITION
  Q_tot(o, a) = Q_theta(o_A, A)[a_A] + Q_theta(o_B, B)[a_B]

DECENTRALISED GREEDY ACTION (used for acting and evaluation)
  a_i = argmax_a Q_theta(o_i, id_i)[a]        # each agent uses only its own observation
"""

VDN_TRAIN = r"""
procedure TRAIN_VDN(E episodes)                       # E = 15,000 or E = 30,000
  initialise theta ; theta_target <- theta ; replay buffer D (capacity 50,000)
  optimiser <- Adam(theta, lr = 5e-4)
  updates <- 0

  for episode e = 0 .. E-1 do
    eps <- max(0.05, 1.0 - 0.95 * e / (0.5 * E))      # linear decay over first half of training
    o <- env.RESET()
    repeat
      for each agent i:                               # independent epsilon-greedy per agent
          a_i <- random action        with probability eps
                 argmax_a Q_theta(o_i, i)[a]  otherwise
      o', r, terminated, truncated <- env.STEP(a_A, a_B)
      d <- terminated or (truncated and obs_mode = "partial")
                                                      # full view has no clock: bootstrap through
                                                      # the time limit; partial view sees time
      D.add(o, (a_A, a_B), r, o', d)
      o <- o'

      if |D| >= 1,000 then                            # warm-up
          sample minibatch B of 64 transitions from D
          for each (o, a, r, o', d) in B:
              # Double-DQN target, decomposed per agent and summed (VDN)
              a*_i   <- argmax_a Q_theta(o'_i, i)[a]                  for i in {A, B}
              y      <- r + gamma * (1 - d) * SUM_i Q_theta_target(o'_i, i)[a*_i]
              Q_tot  <- SUM_i Q_theta(o_i, i)[a_i]
          L <- mean over B of HuberLoss(Q_tot, y)                    # gamma = 0.99
          gradient step on L (clip grad-norm at 10)
          updates <- updates + 1
          if updates mod 500 = 0 then theta_target <- theta
      end if
    until terminated or truncated
    log return, length T, delivered, win = (delivered and T <= 8)
  end for
  save theta (frozen policy)
"""

EVAL = r"""
procedure RUN_EPISODE(policy, fault_t = none, fault_action = none)
  o <- env.RESET() ; G <- 0 ; G_disc <- 0
  repeat
    (a_A, a_B) <- greedy actions of the FROZEN policy (no exploration, no learning)
    if env.t = fault_t then
        intended <- a_A
        a_A <- fault_action                 # fault injected into agent A only, for ONE step
    end if
    k <- env.t
    o, r, terminated, truncated <- env.STEP(a_A, a_B)
    G <- G + r ;  G_disc <- G_disc + 0.99^k * r
  until terminated or truncated
  T   <- env.t
  win <- delivered and T <= 8                # more than 8 steps (or no delivery) = loss
  return T, win, G, G_disc, intended

procedure FAULT_EVALUATION(policy)
  clean <- RUN_EPISODE(policy)               # baseline, no fault
  for fault_t = 0 .. clean.T - 1 do           # every step of the fault-free episode
    for fault_action in {STAY, UP, DOWN, GRAB, DROP} do
      res <- RUN_EPISODE(policy, fault_t, fault_action)
      wrong <- (fault_action != res.intended)
      record res with (fault_t, fault_action, wrong)
  # env and frozen policy are deterministic -> each (fault_t, fault_action) has ONE outcome,
  # so all pairs are enumerated instead of sampled
  report:
    wrong-action fault  = average over pairs with wrong = true   (4 per step)
    random-action fault = average over all 5 actions per step    (noisy actuator)
    win rate, delivery rate, mean steps, mean return, mean discounted return;
    per seed, per fault step, per fault action, and every losing episode
"""


def build(path):
    doc = SimpleDocTemplate(path, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Porter environment and VDN: pseudocode", author="")
    s = [Paragraph("Porter environment and VDN: pseudocode", H1),
         Paragraph("Two agents carry a bag to the goal row of a 5 x 2 grid. They are trained with "
                   "Value Decomposition Networks (VDN), then evaluated with a one-step fault in agent A's "
                   "action. This document matches porter_environment.py, vdn.py and evaluate_faults.py.", SUB)]

    s += [Paragraph("1. Environment at a glance", H2),
          table([["item", "value"],
                 ["grid", "5 rows x 2 lanes; row 0 = goal, row 4 = start"],
                 ["agents", "A in lane 0, B in lane 1; they never change lane and never collide"],
                 ["start", "both agents on row 4, not holding; bag on bag_row (default 1, allowed 1-4)"],
                 ["state", "(row_A, row_B, bag_row, grip_A, grip_B), grips are 0/1"],
                 ["actions", "STAY, UP, DOWN, GRAB, DROP, chosen by both agents at the same time"],
                 ["reward", "-1 per step; the step that delivers gets -1 + 10 = +9"],
                 ["end", "terminated when bag reaches row 0; truncated after horizon = 30 steps"],
                 ["optimal", "5 steps for every bag row; return = 10 - T (-30 without delivery)"],
                 ["win (this study)", "delivered within 8 steps; T > 8 or no delivery is a loss"]],
                [1.3, 5.7]),
          Spacer(1, 4),
          Paragraph("Return by delivery time (discount gamma = 0.99)", CAP),
          table([["steps to deliver T", "5", "6", "7", "8", "9", "10", "11", "12", "no delivery"],
                 ["undiscounted return", "+5", "+4", "+3", "+2", "+1", "0", "-1", "-2", "-30"],
                 ["discounted return", "4.70", "3.66", "2.62", "1.60", "0.58", "-0.43", "-1.42", "-2.41", "-26.03"],
                 ["outcome", "win", "win", "win", "win", "loss", "loss", "loss", "loss", "loss"]],
                [1.5] + [0.6] * 8 + [0.7]),
          Spacer(1, 8),
          algo("Algorithm 1 - Constants and reset", ENV_RESET),
          algo("Algorithm 2 - Step function (deterministic)", ENV_STEP),
          Paragraph("<b>Edge cases that follow from Algorithm 2.</b> If only one agent holds and both choose UP, "
                    "this is not a carry: the holder lets go and both move. If both hold and one stays while "
                    "the other moves, the mover lets go and the bag stays. A joint carry into a wall changes "
                    "nothing, and both agents keep holding. Agents may walk past the bag.", BODY),
          algo("Algorithm 3 - Observations (full and partial)", ENV_OBS)]

    s += [Paragraph("2. VDN: network and decomposition", H2),
          Paragraph("VDN learns one utility Q<sub>i</sub> per agent and trains the sum on the shared team reward. "
                    "Execution is decentralised: each agent picks the argmax of its own Q from its own "
                    "observation. Because the sum is monotone in every Q<sub>i</sub>, the per-agent argmaxes "
                    "together give the argmax of Q<sub>tot</sub>.", BODY),
          algo("Algorithm 4 - Network and greedy action", VDN_NET),
          algo("Algorithm 5 - VDN training loop", VDN_TRAIN),
          KeepTogether([Paragraph("3. Hyperparameters used", H2),
          table([["parameter", "value", "parameter", "value"],
                 ["episodes", "15,000 and 30,000", "seeds", "0-4 for each setting"],
                 ["observation", "full (17) and partial (40)", "bag_row / horizon", "1 / 30"],
                 ["hidden layers", "64, 64 (shared, + agent id)", "optimiser", "Adam, lr 5e-4"],
                 ["discount gamma", "0.99", "loss", "Huber (smooth L1)"],
                 ["batch size", "64", "replay capacity", "50,000"],
                 ["warm-up", "1,000 transitions", "target update", "hard copy every 500 updates"],
                 ["epsilon", "1.0 -> 0.05 over first 50% of episodes", "gradient clip", "norm 10"],
                 ["updates", "one per environment step", "target", "Double DQN"]],
                [1.25, 2.25, 1.25, 2.25])]),
          Spacer(1, 6)]

    s += [Paragraph("4. Frozen evaluation with fault injection on agent A", H2),
          Paragraph("Weights are fixed after training. Both agents act greedily. For exactly one time step, "
                    "agent A's chosen action is replaced by a fault action. Agent B and every other step are "
                    "unchanged.", BODY),
          algo("Algorithm 6 - Evaluation and fault injection", EVAL)]

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 8); c.setFillColor(INK2)
        c.drawString(0.75 * inch, 0.45 * inch, "Porter environment and VDN: pseudocode")
        c.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"page {d.page}")
        c.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    build("docs/porter_vdn_pseudocode.pdf")
    print("wrote docs/porter_vdn_pseudocode.pdf")
