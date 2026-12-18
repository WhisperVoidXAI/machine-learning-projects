# 02 · Deep Q-Network — CartPole

<div dir="rtl">

**وكيل تعلم معزز (Deep Q-Network)** يتعلم موازنة العمود في بيئة CartPole-v1 من Gymnasium.
أُعيدت كتابة المشروع بالكامل بـ PyTorch بدلاً من TensorFlow 1 و tf_slim المتوقفة، مع تحسينات DQN الحديثة.
الوكيل المدرّب يحقق العلامة الكاملة 500/500.

</div>

## Approach

| Component | Implementation |
|---|---|
| Q-network | MLP 4 → 128 → 128 → 2 (PyTorch) |
| Experience replay | 50k transitions, uniform sampling |
| Target network | hard sync every 500 steps |
| Double DQN | online net picks a′, target net evaluates it (reduces over-estimation) |
| Loss | Huber (smooth L1) + gradient clipping |
| Exploration | ε-greedy, 1.0 → 0.02 over 10k steps |
| Terminal handling | only true terminal states stop bootstrapping — **time-limit truncation does not** (the original treated both the same) |
| Model selection | greedy policy evaluated every 20 episodes; best checkpoint kept; stops when solved |

## Results

Solved (greedy average return ≥ 475 over 10 episodes) after **440 episodes / 44.5k steps, ~3 minutes on a CPU**.
The included checkpoint `results/dqn_cartpole.pt` scores **500 / 500 in every evaluation episode**.

![](results/training_rewards.png)

## Run

```bash
python evaluate.py              # evaluate the included trained agent
python evaluate.py --render     # watch it play
python train.py                 # train from scratch
```

> The original documentation in `docs/` describes an Atari Space Invaders agent, but the original code
> trained on CartPole; this version keeps CartPole so results can be reproduced in minutes on a CPU.
