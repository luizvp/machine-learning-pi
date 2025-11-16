import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime, timedelta
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class FaltaPredictor:
    def __init__(self):
        self.model = None
        self.model_trained = False
        self.last_trained_date = None
        self.training_samples = 0
        
        # Tentar carregar modelo existente
        if os.path.exists('model.joblib'):
            self.load_model()
    
    def generate_synthetic_data(self, n_samples=1000):
        """Gerar dados sintéticos para treinar o modelo"""
        np.random.seed(42)
        
        # Gerar características dos pacientes
        idades = np.random.normal(45, 15, n_samples).astype(int)
        idades = np.clip(idades, 18, 80)  # Limitar idade entre 18-80
        
        # Histórico de faltas (0-1, sendo 1 = sempre falta)
        historico_faltas = np.random.beta(2, 5, n_samples)  # Maioria com baixo histórico
        
        # Dia da semana (0=Segunda, 6=Domingo)
        dias_semana = np.random.randint(0, 7, n_samples)
        
        # Diagnósticos (simplified)
        diagnosticos = np.random.choice(['M79.3', 'M25.5', 'M54.5', 'S72.0', 'M17.9'], n_samples)
        
        # Dias desde última consulta
        dias_desde_ultima = np.random.exponential(10, n_samples).astype(int)
        dias_desde_ultima = np.clip(dias_desde_ultima, 1, 90)
        
        # Criar DataFrame
        data = pd.DataFrame({
            'idade': idades,
            'historico_faltas': historico_faltas,
            'dia_semana': dias_semana,
            'diagnostico_cid': diagnosticos,
            'dias_desde_ultima': dias_desde_ultima
        })
        
        # Gerar target (falta=1, comparece=0) baseado nas características
        prob_falta = (
            0.1 +  # Base
            0.3 * data['historico_faltas'] +  # Histórico é o fator mais importante
            0.1 * (data['idade'] > 60).astype(int) +  # Idosos faltam mais
            0.05 * (data['dia_semana'] == 0).astype(int) +  # Segunda-feira
            0.05 * (data['dia_semana'] == 6).astype(int) +  # Domingo
            0.1 * (data['dias_desde_ultima'] > 30).astype(int)  # Muito tempo sem vir
        )
        
        # Adicionar ruído
        prob_falta += np.random.normal(0, 0.05, n_samples)
        prob_falta = np.clip(prob_falta, 0, 1)
        
        # Gerar target binário
        faltou = (np.random.random(n_samples) < prob_falta).astype(int)
        data['faltou'] = faltou
        
        return data
    
    def prepare_features(self, df):
        """Preparar features para o modelo"""
        features = df.copy()
        
        # Encoding para diagnósticos
        diag_mapping = {'M79.3': 0, 'M25.5': 1, 'M54.5': 2, 'S72.0': 3, 'M17.9': 4}
        features['diagnostico_encoded'] = features['diagnostico_cid'].map(diag_mapping).fillna(0)
        
        # Features finais
        X = features[['idade', 'historico_faltas', 'dia_semana', 'diagnostico_encoded', 'dias_desde_ultima']]
        
        return X
    
    def train_initial_model(self):
        """Treinar modelo inicial com dados sintéticos"""
        print("📊 Gerando dados sintéticos para treinamento...")
        
        # Gerar dados sintéticos
        df = self.generate_synthetic_data(1000)
        
        # Preparar features
        X = self.prepare_features(df)
        y = df['faltou']
        
        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Treinar Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Avaliar modelo
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Modelo treinado com acurácia: {accuracy:.2%}")
        
        # Salvar modelo
        self.save_model()
        self.model_trained = True
        self.last_trained_date = datetime.now()
        self.training_samples = len(df)
        
        return accuracy
    
    def predict_falta(self, idade, historico_faltas, dia_semana, diagnostico_cid='M79.3', dias_desde_ultima=7):
        """Predizer probabilidade de falta para um paciente"""
        if not self.model_trained or self.model is None:
            # Usar heurística simples se modelo não estiver treinado
            return self._predict_heuristic(idade, historico_faltas, dia_semana, dias_desde_ultima)
        
        # Preparar dados
        diag_mapping = {'M79.3': 0, 'M25.5': 1, 'M54.5': 2, 'S72.0': 3, 'M17.9': 4}
        diagnostico_encoded = diag_mapping.get(diagnostico_cid, 0)
        
        X = np.array([[idade, historico_faltas, dia_semana, diagnostico_encoded, dias_desde_ultima]])
        
        # Fazer predição
        probabilidade = self.model.predict_proba(X)[0][1]  # Probabilidade de faltar
        
        # Calcular confiança (baseado na diferença entre as probabilidades)
        probas = self.model.predict_proba(X)[0]
        confianca = abs(probas[1] - probas[0])
        
        # Determinar nível de risco
        if probabilidade >= 0.7:
            nivel = 'alto'
        elif probabilidade >= 0.4:
            nivel = 'medio'
        else:
            nivel = 'baixo'
        
        # Fatores de risco
        fatores = self._analyze_risk_factors(idade, historico_faltas, dia_semana, dias_desde_ultima)
        
        # Ação recomendada
        acao = self._get_recommended_action(probabilidade, nivel)
        
        return {
            'probabilidade': probabilidade,
            'confianca': confianca,
            'nivel': nivel,
            'fatores': fatores,
            'acao': acao
        }
    
    def _predict_heuristic(self, idade, historico_faltas, dia_semana, dias_desde_ultima):
        """Predição heurística simples quando modelo não está disponível"""
        # Cálculo baseado em regras simples
        prob_base = 0.15  # 15% base de faltas
        
        # Ajustes baseados em fatores
        if historico_faltas > 0.5:
            prob_base += 0.3
        elif historico_faltas > 0.2:
            prob_base += 0.15
        
        if idade > 65:
            prob_base += 0.1
        elif idade < 25:
            prob_base += 0.05
        
        if dia_semana in [0, 6]:  # Segunda ou domingo
            prob_base += 0.05
        
        if dias_desde_ultima > 30:
            prob_base += 0.1
        
        probabilidade = min(prob_base, 0.95)
        
        return {
            'probabilidade': probabilidade,
            'confianca': 0.6,  # Confiança média para heurística
            'nivel': 'medio' if probabilidade > 0.4 else 'baixo',
            'fatores': self._analyze_risk_factors(idade, historico_faltas, dia_semana, dias_desde_ultima),
            'acao': self._get_recommended_action(probabilidade, 'medio' if probabilidade > 0.4 else 'baixo')
        }
    
    def _analyze_risk_factors(self, idade, historico_faltas, dia_semana, dias_desde_ultima):
        """Analisar fatores de risco"""
        fatores = []
        
        if historico_faltas > 0.4:
            fatores.append("Histórico alto de faltas")
        
        if idade > 65:
            fatores.append("Paciente idoso")
        elif idade < 25:
            fatores.append("Paciente jovem")
        
        if dia_semana == 0:
            fatores.append("Agendamento na segunda-feira")
        elif dia_semana == 6:
            fatores.append("Agendamento no domingo")
        
        if dias_desde_ultima > 30:
            fatores.append("Longo período sem consulta")
        
        return fatores if fatores else ["Nenhum fator de risco identificado"]
    
    def _get_recommended_action(self, probabilidade, nivel):
        """Obter ação recomendada baseada na probabilidade"""
        if probabilidade >= 0.7:
            return "Ligar para confirmar presença + enviar lembrete SMS"
        elif probabilidade >= 0.5:
            return "Enviar lembrete por WhatsApp"
        elif probabilidade >= 0.3:
            return "Enviar lembrete por SMS"
        else:
            return "Monitoramento padrão"
    
    def save_model(self):
        """Salvar modelo treinado"""
        if self.model is not None:
            joblib.dump({
                'model': self.model,
                'trained_date': datetime.now(),
                'training_samples': self.training_samples
            }, 'model.joblib')
    
    def load_model(self):
        """Carregar modelo salvo"""
        try:
            data = joblib.load('model.joblib')
            self.model = data['model']
            self.last_trained_date = data.get('trained_date', datetime.now())
            self.training_samples = data.get('training_samples', 0)
            self.model_trained = True
            print("✅ Modelo carregado com sucesso!")
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            self.model_trained = False
    
    def get_last_trained(self):
        """Obter data do último treinamento"""
        if self.last_trained_date:
            return self.last_trained_date.isoformat()
        return None
    
    def get_training_samples(self):
        """Obter número de amostras de treinamento"""
        return self.training_samples
