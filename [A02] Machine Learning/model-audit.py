#ETAPA 1: IMPORTAR OS MÓDULOS NECESSÁRIOS
import sys
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt #Cria visualizações estáticas, animadas e interativas
import seaborn as sns #visualização de dados estatísticos

#libs do scikit-learn (toolset de ML)
from sklearn.metrics import (
    accuracy_score,
    classification_report, #relatório com precisão, recall e f1-score de cada classe
    confusion_matrix, #tabela com acertos e erros separados por classe
    precision_score,
    recall_score,
    roc_auc_score, #mede se o modelo sabe ORDENAR os clientes do maior para o menor risco
)
from sklearn.model_selection import (
    StratifiedKFold, #divide os dados em partes mantendo a proporção de quem cancelou em cada parte
    cross_val_score, #treina e testa o modelo em cada parte e devolve a nota de cada rodada
    train_test_split,
)

PASTA = Path(__file__).parent

#ETAPA 2: CARREGAR O MODELO E OS DADOS
try:
    print("Carregando 'modelo_churn_v1.pkl' e 'churn_data.csv'...")
    modelo_churn = joblib.load(PASTA / 'modelo_churn_v1.pkl')
    df = pd.read_csv(PASTA / 'churn_data.csv')
    print(f"Sucesso. {len(df)} linhas importadas.")
except FileNotFoundError as erro:
    sys.exit(f"Erro: arquivo não encontrado: {erro.filename}")

#ETAPA 3: RECRIAR A MESMA DIVISÃO DE TREINO E TESTE DO MODEL-CREATOR
X = df.drop('cancelou', axis=1)
y = df['cancelou']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nProporção na base (0 = ficou | 1 = cancelou):")
print(y.value_counts(normalize=True).round(3).to_string())

#ETAPA 4: PERGUNTA 1 - OLHANDO ALÉM DA ACURÁCIA
print("\n" + "=" * 60)
print("PERGUNTA 1: OLHANDO ALÉM DA ACURÁCIA")
print("=" * 60)

previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1]
#predict_proba: devolve a probabilidade de cada classe [chance de ficar, chance de cancelar]
#[:, 1] - pega só a coluna 1, ou seja, a probabilidade de CANCELAR

acuracia = accuracy_score(y_test, previsoes)
auc = roc_auc_score(y_test, probabilidades) #roc_auc_score: usa as probabilidades (não o 0/1) e dá uma nota de 0,5 (sorteio) a 1,0 (perfeito)
recall_cancelou = recall_score(y_test, previsoes, pos_label=1)
referencia = (y_test == 0).mean()

print(classification_report(y_test, previsoes, target_names=['Ficou (0)', 'Cancelou (1)']))
#classification_report: mostra precisão, recall e f1-score de cada classe; o recall da linha "Cancelou (1)" é a resposta da pergunta
print(f"Acurácia do modelo:                    {acuracia:.1%}")
print(f"Acurácia de quem 'chuta' que ninguém cancela: {referencia:.1%}")
print(f"ROC AUC:                               {auc:.3f}")
print(f"Recall da classe cancelou (1):         {recall_cancelou:.1%}")

#ETAPA 5: PERGUNTA 2 - ESTABILIDADE COM VALIDAÇÃO CRUZADA
print("\n" + "=" * 60)
print("PERGUNTA 2: ESTABILIDADE COM VALIDAÇÃO CRUZADA")
print("=" * 60)

validador = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#StratifiedKFold: n_splits=5 divide os dados em 5 partes, cada uma com a mesma proporção de quem cancelou
#em cada rodada, 4 partes treinam e 1 parte testa, até todas as partes terem sido teste

notas_auc = cross_val_score(modelo_churn, X_train, y_train, cv=validador, scoring='roc_auc', n_jobs=-1)
#cross_val_score: treina e testa uma cópia do modelo nas 5 rodadas e devolve 5 notas
#scoring='roc_auc' - a nota de cada rodada é o ROC AUC

for rodada, nota in enumerate(notas_auc, start=1):
    print(f"Rodada {rodada}: AUC = {nota:.3f}")
print(f"Média:         {notas_auc.mean():.3f}") #mean: média das 5 notas
print(f"Desvio padrão: {notas_auc.std():.3f}") #std: desvio padrão; quanto menor, mais estável o modelo
print(f"Variação:      de {notas_auc.min():.3f} a {notas_auc.max():.3f}")

#ETAPA 6: PERGUNTA 3 - MATRIZ DE CONFUSÃO
print("\n" + "=" * 60)
print("PERGUNTA 3: MATRIZ DE CONFUSÃO")
print("=" * 60)

matriz = confusion_matrix(y_test, previsoes)
#confusion_matrix: linhas = realidade | colunas = previsão do modelo
#[[verdadeiro negativo, falso positivo],
# [falso negativo,      verdadeiro positivo]]
vn, fp, fn, vp = matriz.ravel()

print(matriz)
print(f"Falsos negativos (cancelaram e o modelo não avisou): {fn}")
print(f"Falsos positivos (ficaram, mas o modelo apontou risco): {fp}")

plt.figure(figsize=(7, 5.5))
sns.heatmap( #sns.heatmap: transforma a matriz em um gráfico de calor (cores mais escuras = números maiores)
    matriz,
    annot=True, #escreve o número dentro de cada quadrado
    fmt='d', #'d' = número inteiro (sem casas decimais nem notação científica)
    cmap='Blues',
    cbar=False,
    xticklabels=['Ficou (0)', 'Cancelou (1)'], #nomes das colunas (previsão)
    yticklabels=['Ficou (0)', 'Cancelou (1)'], #nomes das linhas (realidade)
    annot_kws={'size': 16},
)
plt.title('Matriz de Confusão - Auditoria do Modelo de Churn', fontsize=13, pad=12) #título do gráfico
plt.xlabel('Previsão do modelo') #nome do eixo horizontal
plt.ylabel('Realidade') #nome do eixo vertical
plt.tight_layout()
plt.savefig(PASTA / 'matriz_auditoria.png', dpi=150) #savefig: salva o gráfico como imagem na pasta do projeto
plt.close()
print("Imagem salva como 'matriz_auditoria.png'.")

#ETAPA 7: BÔNUS - MEXENDO NA RÉGUA DE DECISÃO (THRESHOLD)
print("\n" + "=" * 60)
print("BÔNUS: RÉGUA DE DECISÃO EM 35%")
print("=" * 60)

LIMITE = 0.35
previsoes_35 = (probabilidades >= LIMITE).astype(int)
#threshold: compara cada probabilidade do predict_proba com 0.35; True vira 1 (cancela) e False vira 0 (fica)
#o .predict() faz o mesmo, só que com o corte padrão em 50%

print("Relatório ORIGINAL (corte 50%):")
print(classification_report(y_test, previsoes, target_names=['Ficou (0)', 'Cancelou (1)']))
print(f"Relatório NOVO (corte {LIMITE:.0%}):")
print(classification_report(y_test, previsoes_35, target_names=['Ficou (0)', 'Cancelou (1)']))
#comparar os dois relatórios: com o corte menor o recall sobe e a precisão cai

vn35, fp35, fn35, vp35 = confusion_matrix(y_test, previsoes_35).ravel()
comparacao = pd.DataFrame({
    'Corte 50%': [f"{recall_cancelou:.1%}", f"{precision_score(y_test, previsoes):.1%}", fn, fp],
    f'Corte {LIMITE:.0%}': [f"{recall_score(y_test, previsoes_35):.1%}", f"{precision_score(y_test, previsoes_35):.1%}", fn35, fp35],
}, index=['Recall (cancelou)', 'Precisão (cancelou)', 'Falsos negativos', 'Falsos positivos'])
print(comparacao.to_string())

#ETAPA 8: RESUMO PARA O PARECER TÉCNICO
print("\n" + "=" * 60)
print("RESUMO DA AUDITORIA")
print("=" * 60)
print(f"1. Recall de quem cancelou: {recall_cancelou:.1%} | acurácia {acuracia:.1%} contra {referencia:.1%} do 'chute'")
print(f"2. AUC na validação cruzada: {notas_auc.mean():.3f} ± {notas_auc.std():.3f}")
print(f"3. Falsos negativos: {fn} de {fn + vp} clientes que cancelaram")
print(f"4. Corte em 35%: recall {recall_cancelou:.1%} -> {vp35 / (vp35 + fn35):.1%} | "
      f"falsos negativos {fn} -> {fn35} | falsos positivos {fp} -> {fp35}")


#RESPOSTAS DA ATIVIDADE

#1 RESPOSTA: O Recall foi de 62,4%. Em um primeiro momento a acurácia do modelo de 78,7%, parece muito boa, mas, como a maioria dos clientes fica, um "modelo" que simplesmente dissesse "ninguém vai cancelar" já acertaria 65. A acurácia mistura todos os acertos e esconde justamente o que importa para o negócio, que é encontrar quem vai sair. Por isso o Recall de quem cancela deve ser a métrica principal para este caso.

#2 RESPOSTA: Sim, o modelo manteve um desempenho parecido nas 5 rodadas. A média do ROC AUC foi 0,844 e o desvio padrão, 0,015, que sinaliza muito pouca variação das notas.

#3 RESPOSTA: 79 clientes na condição de falso negativo

#4 RESPOSTA: Ao baixar o corte de 50% para 35%, o Recall subiu de 62,4% para 80,5% e a precisão caiu de 72,8% para 67,9%.

#CONCLUSÃO ATIVIDADE: O modelo funciona bem, ele supera o chute de que ninguém cancela (78,7% contra 65%), ordena bem os clientes por risco (AUC de 0,867) e apresentou boa estabilidade nas 5 rodadas da validação cruzada (desvio de 0,015). O problema encontrado a ser mais bem avaliado no modelo está na régua padrão de 50%, que deixou escapar 79 dos 210 clientes que cancelam.