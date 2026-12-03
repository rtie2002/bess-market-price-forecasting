# Training machine access

Verified on 3 December 2026. This file records connection details only; it contains no password or private-key contents.

| Item | Verified value |
| --- | --- |
| Host | `DESKTOP-5BRNFTF` |
| Tailscale IPv4 | `100.110.55.5` |
| Windows SSH account | `pc` (`desktop-5brnftf\pc`) |
| Local SSH private-key path | `C:\Users\Raymond Tie\.ssh\codex_nilm_ed25519` |
| Remote repository | `D:\Raymond\BESS` |
| Remote Python with CUDA PyTorch | `C:\Users\PC\anaconda3\envs\nilm\python.exe` |
| GPU | NVIDIA GeForce RTX 4090, 24 GiB; PyTorch 2.6.0+cu124 reported CUDA available |

From **Raymond's local Windows machine**, connect with:

```powershell
ssh -i "$env:USERPROFILE\.ssh\codex_nilm_ed25519" pc@100.110.55.5
```

For one remote command, use the full Python path and forward-slash paths to avoid shell quoting problems:

```powershell
ssh -i "$env:USERPROFILE\.ssh\codex_nilm_ed25519" pc@100.110.55.5 'C:/Users/PC/anaconda3/envs/nilm/python.exe D:/Raymond/BESS/project_code/price_forecasting/margin_expert.py --help'
```

To copy one local experiment script into the remote checkout:

```powershell
scp -i "$env:USERPROFILE\.ssh\codex_nilm_ed25519" "C:\Users\Raymond Tie\Desktop\PhD\BESS\project_code\price_forecasting\margin_expert.py" "pc@100.110.55.5:D:/Raymond/BESS/project_code/price_forecasting/margin_expert.py"
```

Before copying code, inspect `git -C D:/Raymond/BESS status --short` remotely so another person's changes are not overwritten. Use a unique `--run-name` for every new run. Local and GPU runs can select different checkpoints, so compare candidates on the **same machine**. Keep source data, checkpoints and generated results out of Git unless explicitly requested.

The current local SSH config has a default `User raymond` for this IP, which is **not** the successful Windows account. Explicitly write `pc@100.110.55.5` as above. If access fails, confirm Tailscale is connected and the remote `sshd` service is running; do not share passwords or private keys in chat.
