# Piston Lab - AME 310 Thermodynamics Virtual Laboratory

Interactive closed-system piston-cylinder simulator (Python + Streamlit).
A fixed mass of gas (air, N2, He, Ar, CO2 or H2; ideal gas) sits under a loaded piston with mechanical
stops, friction and an optional spring. Choose the insulation, ambient temperature, seal leakage and safety
limits, heat or cool it, and watch pressure, temperature, volume, work, and the energy flow respond.
Exceeding a safety limit aborts the run.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `thermo.py` | Physics only: First Law, ideal gas (6 gases), piston force balance, spring, exact event-based integration, optional heat loss, leakage and safety limits |
| `validation.py` | Energy / mass conservation, quiz-problem hand calculations, step-size independence (`python validation.py`) |
| `missions.py` | Nine missions (top-stop runs, spring, polytropic, solar irrigator, and three emergencies: cooling failure, damaged insulation, leaking seal) with time limits, medals and engineering-based scoring |
| `polytropic.py` | Polytropic processes P·Vⁿ = const (n = 0, 1, γ, ∞ or custom), process comparison |
| `irrigation.py` | Real-world application: solar-heated gas cylinder as a hydraulic press watering two plants |
| `irrigation_html.py` | Browser-side animation of the irrigator |
| `dashboard_html.py` | Browser-side animated dashboard (canvas piston with molecules, live charts, energy bars, energy-flow diagram, drag-the-piston scrubbing, play/pause/speed/step); runs at full frame rate |
| `visuals.py` | Matplotlib figures for the report investigations (`investigations.py`) |
| `app.py` | Streamlit interface only (menu, missions, free play, polytropic lab, solar irrigator, comparison, model + validation page) |
| `investigations.py` | Generates the five investigations for the report (`investigations/`) |

## Deploy (Streamlit Community Cloud)
1. Create a GitHub repo and upload this folder (or `git init`, `git add .`, `git commit`, `git push`).
2. Go to https://share.streamlit.io, sign in with GitHub, **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Deploy and send the private link with your submission.

## Real-device features (added after feedback)
* **Gas type**: air, nitrogen, helium, argon, carbon dioxide, hydrogen (each with its own R and cv).
* **Heat loss and insulation**: Q_loss = UA (T - T_ambient) dt, UA = 0.010 kW/K x (1 - insulation quality), with an ambient-temperature input.
* **Leakage**: dm = m x lambda x (P - P_atm)/100 kPa x dt; the leaked gas carries its internal energy out (Q - W - E_leak = dU).
* **Consequences**: a cylinder pressure limit (relief valve) and a temperature limit (seal failure) end the run with a warning.
* **Energy-flow (Sankey) diagram** of heat in, heat lost, work, internal energy and leaked energy.
* **Controls**: play / pause, 0.5x-4x speed, step forward/back, scrub bar, and drag the piston to move through the run.
* **Missions 7-9** (emergencies) with time limits; every mission awards a medal (gold >= 90, silver >= 75, bronze) shown in the sidebar.
* **Lab-apparatus style readouts**: a pressure dial gauge (with the safety limit in red), temperature in K and degrees C, V/T, gas mass, and a live PV/(mT) = R check; labelled state 1 / state 2 on the P-V diagram.
* **Data table and CSV download** of every run (Free Play and the heating missions), like a data-logging panel.
