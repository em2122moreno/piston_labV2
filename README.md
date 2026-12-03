# Piston Lab - AME 310 Thermodynamics Virtual Laboratory

Interactive closed-system piston-cylinder simulator (Python + Streamlit).
A fixed mass of air (ideal gas) sits under a loaded piston with mechanical stops and friction.
Heat or cool it and watch pressure, temperature, volume, work, and energy respond.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `thermo.py` | Physics only: First Law, ideal gas, piston force balance, exact event-based integration |
| `validation.py` | Energy / mass conservation, quiz-problem hand calculations, step-size independence (`python validation.py`) |
| `missions.py` | Six missions (top-stop runs, spring, polytropic, solar irrigator) with engineering-based scoring |
| `polytropic.py` | Polytropic processes P·Vⁿ = const (n = 0, 1, γ, ∞ or custom), process comparison |
| `irrigation.py` | Real-world application: solar-heated gas cylinder as a hydraulic press watering two plants |
| `irrigation_html.py` | Browser-side animation of the irrigator |
| `dashboard_html.py` | Browser-side animated dashboard (canvas piston, live charts, energy bars); runs at full frame rate |
| `visuals.py` | Matplotlib figures for the report investigations (`investigations.py`) |
| `app.py` | Streamlit interface only (menu, missions, free play, polytropic lab, solar irrigator, comparison, model + validation page) |
| `investigations.py` | Generates the five investigations for the report (`investigations/`) |

## Deploy (Streamlit Community Cloud)
1. Create a GitHub repo and upload this folder (or `git init`, `git add .`, `git commit`, `git push`).
2. Go to https://share.streamlit.io, sign in with GitHub, **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Deploy and send the private link with your submission.
