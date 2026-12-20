"""Constantes du projet."""

N_SENSORS = 12
SENSORS = [f"s{i}" for i in range(1, N_SENSORS + 1)]
INFORMATIVE = SENSORS[:8]  # vérité terrain du simulateur : s9..s12 sont du bruit pur
N_REGIMES = 3
RUL_CAP = 125  # RUL plafonnée : on ne cherche pas à prédire « 300 cycles » vs « 250 »
BASELINE_CYCLES = 15  # cycles initiaux servant à calibrer la « signature saine » de chaque machine
WINDOW_SHORT, WINDOW_LONG = 5, 20
SEED = 7

# Coûts de maintenance (unités arbitraires)
COST_FAILURE = 100.0  # panne non planifiée
COST_PLANNED = 10.0  # intervention planifiée
COST_WASTE_PER_CYCLE = 0.4  # vie utile gaspillée par cycle restant
PATIENCE = 3  # alertes consécutives exigées avant d'agir
