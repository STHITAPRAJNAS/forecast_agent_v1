# Model Selector for Time Series Forecasting
# TODO: Add implementation 
import random
import numpy as np
from deap import base, creator, tools, algorithms
import pandas as pd
try:
    from backend.forecasting_engine.models.arima import AutoARIMAForecaster
    from backend.forecasting_engine.models.mlp import MLPForecaster
    from backend.forecasting_engine.models.transformer import TransformerForecaster
except ImportError:
    from forecasting_engine.models.arima import AutoARIMAForecaster
    from forecasting_engine.models.mlp import MLPForecaster
    from forecasting_engine.models.transformer import TransformerForecaster

class GeneticModelSelector:
    def __init__(self, y: pd.Series, forecast_horizon: int, population_size=10, n_generations=5):
        self.y = y
        self.forecast_horizon = forecast_horizon
        self.population_size = population_size
        self.n_generations = n_generations
        self.train_y = y.iloc[:-forecast_horizon]
        self.valid_y = y.iloc[-forecast_horizon:]
        self._setup_deap()

    def _setup_deap(self):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", dict, fitness=creator.FitnessMin)
        self.toolbox = base.Toolbox()
        self.toolbox.register("individual", self._create_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self._evaluate_fitness)
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate)
        self.toolbox.register("select", tools.selTournament, tournsize=3)

    def _create_individual(self):
        model_type = random.choice(['ARIMA', 'MLP', 'Transformer'])
        params = {'model_type': model_type}
        if model_type == 'ARIMA':
            params.update({'seasonal_period': random.choice([1, 2, 3]), 'max_p': 5, 'max_q': 5})
        else: # MLP or Transformer
            params.update({
                'lookback': random.randint(self.forecast_horizon, self.forecast_horizon * 3),
                'horizon': self.forecast_horizon, 'epochs': 50, 'lr': random.uniform(0.0001, 0.01)
            })
        return creator.Individual(params)

    def _evaluate_fitness(self, individual):
        try:
            model_type = individual['model_type']
            params = {k: v for k, v in individual.items() if k!= 'model_type'}
            if model_type == 'ARIMA': model = AutoARIMAForecaster(**params)
            elif model_type == 'MLP': model = MLPForecaster(**params)
            elif model_type == 'Transformer': model = TransformerForecaster(**params)
            else: return (float('inf'),)
            
            model.fit(self.train_y)
            predictions = model.predict(horizon=self.forecast_horizon, return_conf_int=False)
            mape = np.mean(np.abs((self.valid_y.values - predictions.values) / self.valid_y.values)) * 100
            return (mape,)
        except Exception:
            return (float('inf'),)

    def _crossover(self, ind1, ind2):
        if ind1['model_type'] == ind2['model_type']:
            for key in ind1:
                if key!= 'model_type' and random.random() < 0.5:
                    ind1[key], ind2[key] = ind2[key], ind1[key]
        return ind1, ind2

    def _mutate(self, individual):
        if random.random() < 0.1:
            new_ind = self._create_individual()
            individual.clear(); individual.update(new_ind)
        else:
            if individual['model_type'] == 'ARIMA':
                individual['seasonal_period'] = random.choice([1, 2, 3])
            else:
                individual['lr'] = random.uniform(0.0001, 0.01)
        return individual,

    def find_best_model(self):
        pop = self.toolbox.population(n=self.population_size)
        hof = tools.HallOfFame(1)
        algorithms.eaSimple(pop, self.toolbox, cxpb=0.5, mutpb=0.2, ngen=self.n_generations, halloffame=hof, verbose=False)
        
        best_params = hof[0]
        model_type = best_params['model_type']
        params = {k: v for k, v in best_params.items() if k!= 'model_type'}

        if model_type == 'ARIMA': best_model = AutoARIMAForecaster(**params)
        elif model_type == 'MLP': params['epochs'] = 200; best_model = MLPForecaster(**params)
        elif model_type == 'Transformer': params['epochs'] = 200; best_model = TransformerForecaster(**params)
        else: raise ValueError("Unknown model type")
            
        print(f"Retraining best model ({model_type}) on full dataset...")
        best_model.fit(self.y)
        return best_model, best_params