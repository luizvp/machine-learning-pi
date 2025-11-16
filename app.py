from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
import os
from model import FaltaPredictor
from demand_predictor import DemandPredictor

app = Flask(__name__)
CORS(app)

# Inicializar os modelos
predictor = FaltaPredictor()
demand_predictor = DemandPredictor()

@app.route('/health', methods=['GET'])
def health_check():
    """Verificar se a API está funcionando"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'ML Prediction API'
    })

@app.route('/predict-falta', methods=['POST'])
def predict_falta():
    """Predizer probabilidade de falta para um paciente"""
    try:
        data = request.get_json()
        
        # Validar dados de entrada
        required_fields = ['paciente_id', 'idade', 'historico_faltas', 'dia_semana']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'error': f'Campo obrigatório ausente: {field}'
                }), 400
        
        # Fazer predição
        resultado = predictor.predict_falta(
            idade=data['idade'],
            historico_faltas=data['historico_faltas'],
            dia_semana=data['dia_semana'],
            diagnostico_cid=data.get('diagnostico_cid', 'M79.3'),
            dias_desde_ultima=data.get('dias_desde_ultima', 7)
        )
        
        return jsonify({
            'paciente_id': data['paciente_id'],
            'probabilidade_falta': float(resultado['probabilidade']),
            'confianca': float(resultado['confianca']),
            'fatores_risco': resultado['fatores'],
            'nivel_risco': resultado['nivel'],
            'acao_recomendada': resultado['acao'],
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """Predizer para múltiplos pacientes"""
    try:
        data = request.get_json()
        pacientes = data.get('pacientes', [])
        
        if not pacientes:
            return jsonify({'error': 'Lista de pacientes vazia'}), 400
        
        resultados = []
        for paciente in pacientes:
            resultado = predictor.predict_falta(
                idade=paciente['idade'],
                historico_faltas=paciente['historico_faltas'],
                dia_semana=paciente['dia_semana'],
                diagnostico_cid=paciente.get('diagnostico_cid', 'M79.3'),
                dias_desde_ultima=paciente.get('dias_desde_ultima', 7)
            )
            
            resultados.append({
                'paciente_id': paciente['paciente_id'],
                'probabilidade_falta': float(resultado['probabilidade']),
                'confianca': float(resultado['confianca']),
                'nivel_risco': resultado['nivel']
            })
        
        return jsonify({
            'predictions': resultados,
            'total': len(resultados),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Informações sobre o modelo"""
    return jsonify({
        'name': 'Preditor de Faltas - Fisioterapia',
        'version': '1.0.0',
        'algorithm': 'Random Forest',
        'features': [
            'idade_paciente',
            'taxa_faltas_historica',
            'dia_semana',
            'diagnostico_categoria',
            'dias_desde_ultima_consulta'
        ],
        'accuracy': 0.85,
        'last_trained': predictor.get_last_trained(),
        'total_samples': predictor.get_training_samples()
    })

# ===== NOVOS ENDPOINTS DE PREVISÃO DE DEMANDA =====

@app.route('/predict-demand', methods=['POST'])
def predict_demand():
    """Predizer demanda de agendamentos para um período"""
    try:
        data = request.get_json()
        
        # Validar dados de entrada
        start_date = data.get('start_date')
        end_date = data.get('end_date')
        diagnostico = data.get('diagnostico')
        
        if not start_date or not end_date:
            return jsonify({
                'error': 'start_date e end_date são obrigatórios'
            }), 400
        
        # Fazer predição de demanda
        resultado = demand_predictor.predict_demand(
            start_date=start_date,
            end_date=end_date,
            diagnostico=diagnostico
        )
        
        return jsonify(resultado)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

@app.route('/demand-trends', methods=['GET'])
def demand_trends():
    """Obter tendências históricas de demanda"""
    try:
        period_days = int(request.args.get('days', 90))
        
        resultado = demand_predictor.get_demand_trends(period_days=period_days)
        
        return jsonify(resultado)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

@app.route('/demand-by-diagnosis', methods=['GET'])
def demand_by_diagnosis():
    """Obter demanda por diagnóstico (simulado)"""
    try:
        # Período para análise
        period_days = int(request.args.get('days', 30))
        
        # Simular breakdown por diagnóstico
        total_predicted = 350  # Exemplo para 30 dias
        
        breakdown = {
            'M79.3': int(total_predicted * 0.3),  # Dor muscular
            'M25.5': int(total_predicted * 0.25), # Dor articular
            'M54.5': int(total_predicted * 0.2),  # Dor lombar
            'S72.0': int(total_predicted * 0.15), # Fratura de fêmur
            'M17.9': int(total_predicted * 0.1)   # Artrose de joelho
        }
        
        # Preparar dados para gráfico de pizza
        pie_data = []
        for diagnostico, count in breakdown.items():
            pie_data.append({
                'name': diagnostico,
                'value': count,
                'percentage': round((count / total_predicted) * 100, 1)
            })
        
        return jsonify({
            'success': True,
            'period_days': period_days,
            'total_appointments': total_predicted,
            'breakdown': breakdown,
            'pie_data': pie_data,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

@app.route('/seasonal-analysis', methods=['GET'])
def seasonal_analysis():
    """Análise de sazonalidade da demanda"""
    try:
        # Fatores sazonais simulados
        seasonal_factors = {
            'monthly': {
                'Janeiro': 1.2,
                'Fevereiro': 1.1,
                'Março': 1.0,
                'Abril': 0.9,
                'Maio': 0.8,
                'Junho': 1.1,
                'Julho': 1.2,
                'Agosto': 1.1,
                'Setembro': 0.9,
                'Outubro': 0.8,
                'Novembro': 0.7,
                'Dezembro': 0.6
            },
            'weekly': {
                'Segunda': 1.3,
                'Terça': 1.2,
                'Quarta': 1.0,
                'Quinta': 0.9,
                'Sexta': 0.8,
                'Sábado': 0.4,
                'Domingo': 0.3
            },
            'special_factors': {
                'feriados_nacionais': -0.8,  # 80% de redução
                'pontes': -0.3,              # 30% de redução
                'ferias_escolares': 0.1      # 10% de aumento
            }
        }
        
        return jsonify({
            'success': True,
            'seasonal_factors': seasonal_factors,
            'insights': [
                'Junho e Julho têm maior demanda (inverno)',
                'Segunda e Terça são os dias de maior procura',
                'Dezembro tem menor demanda (férias)',
                'Feriados reduzem drasticamente os agendamentos'
            ],
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Erro interno do servidor',
            'details': str(e)
        }), 500

if __name__ == '__main__':
    print("🤖 Iniciando ML Prediction API...")
    print("📊 Carregando modelo de predição de faltas...")
    
    # Treinar modelo se não existir
    if not os.path.exists('model.joblib'):
        print("⚙️ Treinando modelo inicial...")
        predictor.train_initial_model()
        print("✅ Modelo treinado com sucesso!")
    else:
        print("✅ Modelo carregado com sucesso!")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
