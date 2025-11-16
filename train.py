#!/usr/bin/env python3
"""
Script para treinar e testar o modelo de predição de faltas
"""

from model import FaltaPredictor
import pandas as pd
import numpy as np
from datetime import datetime

def main():
    print("🤖 Sistema de Predição de Faltas - Fisioterapia")
    print("=" * 50)
    
    # Inicializar preditor
    predictor = FaltaPredictor()
    
    # Treinar modelo inicial
    print("\n1. Treinando modelo...")
    accuracy = predictor.train_initial_model()
    print(f"Acurácia do modelo: {accuracy:.2%}")
    
    # Testar com alguns exemplos
    print("\n2. Testando predições...")
    
    test_cases = [
        {
            'nome': 'Paciente Jovem - Baixo Risco',
            'idade': 25,
            'historico_faltas': 0.1,
            'dia_semana': 2,  # Terça
            'diagnostico_cid': 'M79.3',
            'dias_desde_ultima': 7
        },
        {
            'nome': 'Paciente Idoso - Alto Histórico',
            'idade': 70,
            'historico_faltas': 0.6,
            'dia_semana': 0,  # Segunda
            'diagnostico_cid': 'M54.5',
            'dias_desde_ultima': 45
        },
        {
            'nome': 'Paciente Médio - Risco Moderado',
            'idade': 45,
            'historico_faltas': 0.3,
            'dia_semana': 6,  # Domingo
            'diagnostico_cid': 'M25.5',
            'dias_desde_ultima': 14
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n📋 Caso {i}: {case['nome']}")
        print(f"   Idade: {case['idade']} anos")
        print(f"   Histórico de faltas: {case['historico_faltas']:.1%}")
        print(f"   Dia da semana: {['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom'][case['dia_semana']]}")
        print(f"   Diagnóstico: {case['diagnostico_cid']}")
        print(f"   Dias desde última consulta: {case['dias_desde_ultima']}")
        
        resultado = predictor.predict_falta(
            idade=case['idade'],
            historico_faltas=case['historico_faltas'],
            dia_semana=case['dia_semana'],
            diagnostico_cid=case['diagnostico_cid'],
            dias_desde_ultima=case['dias_desde_ultima']
        )
        
        print(f"   🎯 Probabilidade de falta: {resultado['probabilidade']:.1%}")
        print(f"   🔒 Confiança: {resultado['confianca']:.1%}")
        print(f"   ⚠️  Nível de risco: {resultado['nivel'].upper()}")
        print(f"   💡 Ação recomendada: {resultado['acao']}")
        print(f"   📊 Fatores: {', '.join(resultado['fatores'])}")
    
    print(f"\n✅ Modelo treinado e salvo com sucesso!")
    print(f"📁 Arquivo: model.joblib")
    print(f"🗓️ Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    
    return True

if __name__ == "__main__":
    main()
