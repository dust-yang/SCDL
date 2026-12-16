"""Fixed baseline budgets and method names."""

DEEP = {'tcn': 1200, 'mt': 600, 'hpl': 10, 'rcus': 100, 'timesiam': 50}
WEAK = ('uws', 'dugong')
METHODS = ('TANO', *DEEP, *WEAK)
NAMES = {'TANO': 'TANO', 'tcn': 'Supervised TCN', 'mt': 'Mean Teacher',
         'hpl': 'Heteroscedastic-PL', 'rcus': 'SSR-RCUS', 'timesiam': 'TimeSiam',
         'uws': 'UWS', 'dugong': 'Dugong-Ordinal'}
SEEDS = (1, 11, 101, 1001, 2026)
PRE_EPOCHS = 100
FINE_LR = .001
