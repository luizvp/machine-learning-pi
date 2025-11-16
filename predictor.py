import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import holidays
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import joblib
import os
warnings.filterwarnings('ignore')

class DemandPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.model_trained = False
        self.last_trained_date = None
        self.training_samples = 0
        
        # Calendário de feriados brasileiros
        self.br_holidays = holidays.Brazil()
        
        # Tentar carregar modelo existente
        if os.path.exists('demand_model.joblib'):
            self.load_model()
    
    def generate_synthetic_demand_data(self, start_date='2022-01-01', end_date='2024-12-31'):
        """Gerar dados sintéticos de demanda para treinamento"""
        np.random.seed(42)
        
        # Gerar datas
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(date_range)
        
        # Componentes de sazonalidade
        df = pd.DataFrame({'date': date_range})
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.dayofweek  # 0=Segunda, 6=Domingo
        df['day_of_year'] = df['date'].dt.dayofyear
        df['is_weekend'] = df['day_of_week'] >= 5
        df['is_holiday'] = df['date'].apply(lambda x: x in self.br_holidays)
        
        # Sazonalidade mensal (fisioterapia tem mais demanda no inverno)
        seasonal_monthly = np.array([
            1.2,   # Janeiro - pós férias, volta das atividades
            1.1,   # Fevereiro
            1.0,   # Março
            0.9,   # Abril
            0.8,   # Maio - outono
            1.1,   # Junho - inverno, mais lesões
            1.2,   # Julho - férias escolares, esportes
            1.1,   # Agosto
            0.9,   # Setembro - primavera
            0.8,   # Outubro
            0.7,   # Novembro
            0.6    # Dezembro - férias, menos atividade
        ])
        df['seasonal_monthly'] = df['month'].map(dict(enumerate(seasonal_monthly, 1)))
        
        # Sazonalidade semanal (segunda e terça mais movimento)
        seasonal_weekly = np.array([1.3, 1.2, 1.0, 0.9, 0.8, 0.4, 0.3])  # Seg a Dom
        df['seasonal_weekly'] = df['day_of_week'].map(dict(enumerate(seasonal_weekly)))
        
        # Tendência geral (crescimento da clínica)
        df['trend'] = 1 + (df['day_of_year'] / 365 * 0.1 * (df['year'] - 2022))
        
        # Base de agendamentos por dia
        base_appointments = 15
        
        # Cálculo da demanda
        df['base_demand'] = base_appointments * df['seasonal_monthly'] * df['seasonal_weekly'] * df['trend']
        
        # Ajustes por fatores especiais
        df['base_demand'] *= np.where(df['is_weekend'], 0.2, 1.0)  # Final de semana muito baixo
        df['base_demand'] *= np.where(df['is_holiday'], 0.1, 1.0)  # Feriados muito baixos
        
        # Adicionar ruído realístico
        noise = np.random.poisson(lam=2, size=n_days) - 2  # Ruído poisson centrado
        df['appointments'] = np.maximum(0, df['base_demand'] + noise).round().astype(int)
        
        # Simular demanda por diagnóstico
        diagnosticos = ['M79.3', 'M25.5', 'M54.5', 'S72.0', 'M17.9']
        diag_proportions = [0.3, 0.25, 0.2, 0.15, 0.1]  # Proporções por CID
        
        for i, diag in enumerate(diagnosticos):
            # Adicionar sazonalidade específica por diagnóstico
            if diag == 'M79.3':  # Dor muscular - mais no inverno
                seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * df['day_of_year'] / 365 + np.pi)
            elif diag == 'S72.0':  # Fraturas - mais no verão (atividades)
                seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * df['day_of_year'] / 365)
            else:
                seasonal_factor = 1
            
            df[f'appointments_{diag}'] = (
                df['appointments'] * diag_proportions[i] * seasonal_factor
            ).round().astype(int)
        
        return df
    
    def prepare_features(self, df):
        """Preparar features para o modelo"""
        features = df.copy()
        
        # Features temporais
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        features['day_of_year_sin'] = np.sin(2 * np.pi * features['day_of_year'] / 365)
        features['day_of_year_cos'] = np.cos(2 * np.pi * features['day_of_year'] / 365)
        features['day_of_week_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['day_of_week_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        
        # Features de feriados e finais de semana
        features['is_weekend_int'] = features['is_weekend'].astype(int)
        features['is_holiday_int'] = features['is_holiday'].astype(int)
        
        # Features de lag (demanda dos dias anteriores)
        if 'appointments' in features.columns:
            features['appointments_lag_1'] = features['appointments'].shift(1).fillna(0)
            features['appointments_lag_7'] = features['appointments'].shift(7).fillna(0)
            features['appointments_rolling_7'] = features['appointments'].rolling(7, min_periods=1).mean()
            features['appointments_rolling_30'] = features['appointments'].rolling(30, min_periods=1).mean()
        else:
            # Para predição futura, usar médias históricas
            features['appointments_lag_1'] = 15
            features['appointments_lag_7'] = 15
            features['appointments_rolling_7'] = 15
            features['appointments_rolling_30'] = 15
        
        # Selecionar features finais
        feature_columns = [
            'month_sin', 'month_cos', 'day_of_year_sin', 'day_of_year_cos',
            'day_of_week_sin', 'day_of_week_cos', 'is_weekend_int', 'is_holiday_int',
            'appointments_lag_1', 'appointments_lag_7', 'appointments_rolling_7', 'appointments_rolling_30'
        ]
        
        return features[feature_columns]
    
    def train_initial_model(self):
        """Treinar modelo inicial com dados sintéticos"""
        print("📊 Gerando dados sintéticos de demanda...")
        
        # Gerar dados sintéticos
        df = self.generate_synthetic_demand_data()
        
        # Preparar features
        X = self.prepare_features(df)
        y = df['appointments']
        
        # Remover NaN (primeiras linhas com lag)
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X_clean = X[mask]
        y_clean = y[mask]
        
        # Escalar features
        X_scaled = self.scaler.fit_transform(X_clean)
        
        # Treinar modelo (usando regressão linear por simplicidade)
        self.model = LinearRegression()
        self.model.fit(X_scaled, y_clean)
        
        # Avaliar modelo
        train_score = self.model.score(X_scaled, y_clean)
        print(f"✅ Modelo de demanda treinado com R² = {train_score:.3f}")
        
        # Salvar modelo
        self.save_model()
        self.model_trained = True
        self.last_trained_date = datetime.now()
        self.training_samples = len(X_clean)
        
        return train_score
    
    def predict_demand(self, start_date, end_date, diagnostico=None):
        """Predizer demanda para um período"""
        if not self.model_trained or self.model is None:
            return self._predict_heuristic_demand(start_date, end_date)
        
        try:
            # Criar range de datas
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            # Preparar DataFrame
            df_pred = pd.DataFrame({'date': date_range})
            df_pred['year'] = df_pred['date'].dt.year
            df_pred['month'] = df_pred['date'].dt.month
            df_pred['day_of_week'] = df_pred['date'].dt.dayofweek
            df_pred['day_of_year'] = df_pred['date'].dt.dayofyear
            df_pred['is_weekend'] = df_pred['day_of_week'] >= 5
            df_pred['is_holiday'] = df_pred['date'].apply(lambda x: x in self.br_holidays)
            
            # Preparar features
            X_pred = self.prepare_features(df_pred)
            X_pred_scaled = self.scaler.transform(X_pred)
            
            # Fazer predição
            predictions = self.model.predict(X_pred_scaled)
            predictions = np.maximum(0, predictions).round().astype(int)
            
            # Calcular estatísticas
            total_predicted = int(predictions.sum())
            daily_avg = float(predictions.mean())
            
            # Identificar picos e vales
            peak_days = df_pred.loc[predictions.argmax(), 'date'].strftime('%Y-%m-%d')
            low_days = df_pred.loc[predictions.argmin(), 'date'].strftime('%Y-%m-%d')
            
            # Calcular impacto de feriados
            holiday_days = df_pred[df_pred['is_holiday']]['date']
            holiday_impact = 0
            if len(holiday_days) > 0:
                normal_days_pred = predictions[~df_pred['is_holiday']]
                holiday_days_pred = predictions[df_pred['is_holiday']]
                if len(normal_days_pred) > 0 and len(holiday_days_pred) > 0:
                    holiday_impact = int(holiday_days_pred.mean() - normal_days_pred.mean())
            
            # Breakdown por diagnóstico (estimativa baseada em proporções)
            diagnostico_breakdown = {}
            if diagnostico:
                # Se específico para um diagnóstico, ajustar predição
                diag_factors = {
                    'M79.3': 0.3,
                    'M25.5': 0.25, 
                    'M54.5': 0.2,
                    'S72.0': 0.15,
                    'M17.9': 0.1
                }
                factor = diag_factors.get(diagnostico, 0.3)
                total_predicted = int(total_predicted * factor)
                diagnostico_breakdown[diagnostico] = total_predicted
            else:
                diagnostico_breakdown = {
                    'M79.3': int(total_predicted * 0.3),
                    'M25.5': int(total_predicted * 0.25),
                    'M54.5': int(total_predicted * 0.2),
                    'S72.0': int(total_predicted * 0.15),
                    'M17.9': int(total_predicted * 0.1)
                }
            
            # Preparar dados de série temporal
            forecast_data = []
            for i, date in enumerate(date_range):
                forecast_data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'predicted': int(predictions[i]),
                    'confidence_lower': max(0, int(predictions[i] * 0.8)),
                    'confidence_upper': int(predictions[i] * 1.2)
                })
            
            return {
                'success': True,
                'period': f"{start_date} to {end_date}",
                'predicted_appointments': total_predicted,
                'daily_average': daily_avg,
                'confidence_interval': [int(total_predicted * 0.85), int(total_predicted * 1.15)],
                'seasonal_factors': {
                    'peak_day': peak_days,
                    'lowest_day': low_days,
                    'weekend_factor': 0.2,
                    'holiday_factor': 0.1
                },
                'holiday_impact': holiday_impact,
                'diagnostico_breakdown': diagnostico_breakdown,
                'forecast_data': forecast_data,
                'model_confidence': 0.8,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            print(f"❌ Erro na predição de demanda: {e}")
            return self._predict_heuristic_demand(start_date, end_date)
    
    def _predict_heuristic_demand(self, start_date, end_date):
        """Predição heurística quando modelo não está disponível"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(date_range)
        
        # Estimativas baseadas em regras simples
        base_daily = 15
        weekend_factor = 0.2
        holiday_factor = 0.1
        
        total_predicted = 0
        forecast_data = []
        
        for date in date_range:
            daily_pred = base_daily
            
            # Ajustar por dia da semana
            if date.dayofweek >= 5:  # Final de semana
                daily_pred *= weekend_factor
            elif date.dayofweek == 0:  # Segunda-feira
                daily_pred *= 1.3
            elif date.dayofweek == 1:  # Terça-feira
                daily_pred *= 1.2
            
            # Ajustar por feriados
            if date in self.br_holidays:
                daily_pred *= holiday_factor
            
            daily_pred = max(0, int(daily_pred))
            total_predicted += daily_pred
            
            forecast_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'predicted': daily_pred,
                'confidence_lower': max(0, int(daily_pred * 0.7)),
                'confidence_upper': int(daily_pred * 1.3)
            })
        
        return {
            'success': True,
            'period': f"{start_date} to {end_date}",
            'predicted_appointments': int(total_predicted),
            'daily_average': total_predicted / n_days,
            'confidence_interval': [int(total_predicted * 0.8), int(total_predicted * 1.2)],
            'seasonal_factors': {
                'weekend_factor': weekend_factor,
                'holiday_factor': holiday_factor
            },
            'holiday_impact': -5,
            'diagnostico_breakdown': {
                'M79.3': int(total_predicted * 0.3),
                'M25.5': int(total_predicted * 0.25),
                'M54.5': int(total_predicted * 0.2),
                'S72.0': int(total_predicted * 0.15),
                'M17.9': int(total_predicted * 0.1)
            },
            'forecast_data': forecast_data,
            'model_confidence': 0.6,
            'timestamp': datetime.now().isoformat(),
            'source': 'heuristic'
        }
    
    def get_demand_trends(self, period_days=90):
        """Obter tendências de demanda para análise"""
        if not self.model_trained:
            # Gerar dados sintéticos para demonstração
            end_date = datetime.now()
            start_date = end_date - timedelta(days=period_days)
            df_historical = self.generate_synthetic_demand_data(
                start_date.strftime('%Y-%m-%d'),
                end_date.strftime('%Y-%m-%d')
            )
            
            historical_data = []
            for _, row in df_historical.iterrows():
                historical_data.append({
                    'date': row['date'].strftime('%Y-%m-%d'),
                    'appointments': int(row['appointments'])
                })
            
            return {
                'success': True,
                'historical_data': historical_data,
                'period_days': period_days,
                'average_daily': df_historical['appointments'].mean(),
                'trend_direction': 'stable',
                'seasonality_detected': True
            }
        
        return {'success': False, 'error': 'Dados históricos não disponíveis'}
    
    def save_model(self):
        """Salvar modelo treinado"""
        if self.model is not None:
            joblib.dump({
                'model': self.model,
                'scaler': self.scaler,
                'trained_date': datetime.now(),
                'training_samples': self.training_samples
            }, 'demand_model.joblib')
    
    def load_model(self):
        """Carregar modelo salvo"""
        try:
            data = joblib.load('demand_model.joblib')
            self.model = data['model']
            self.scaler = data['scaler']
            self.last_trained_date = data.get('trained_date', datetime.now())
            self.training_samples = data.get('training_samples', 0)
            self.model_trained = True
            print("✅ Modelo de demanda carregado com sucesso!")
        except Exception as e:
            print(f"❌ Erro ao carregar modelo de demanda: {e}")
            self.model_trained = False
