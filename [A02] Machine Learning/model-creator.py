#ETAPA 1: IMPORTAR OS MÓDULOS NECESSÁRIOS
import pandas as pd #ferramenta para trabalhar com tabelas
import joblib #lib para salvar e carregar modelos de machine learning

#libs do scikit-learn (toolset de IA e ML)
from sklearn.ensemble import RandomForestClassifier #algoritimo de previsão
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score #classes de análise de desempenho
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split #classes para dividir e validar o modelo
from sklearn.pipeline import Pipeline #monta o fluxo de criação do modelo
from sklearn.preprocessing import StandardScaler #padronizar números

#ETAPA 2: LER O ARQUIVO .CSV
try:   
    print ("Carregando arquivo 'churn_data.csv")
    df = pd.read_csv('churn_data.csv')
    print(f"Sucesso. {len(df)} linhas importadas.")
except FileNotFoundError:
    print("Erro: Arquivo não encontrado.")
    exit()

#ETAPA 3: PRÉ-PROCESSAMENTO DOS DADOS
#3.1 separando perguntas (x) de respostas (y)
X = df.drop('cancelou', axis=1) #tudo menos a coluna cancelou
y = df['cancelou'] #variável alvo target (resposta)

#3.2 dividindo treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#test_size - define que 20% dos dados vão para teste
#random_estate - quantidade de vezes que os dados são embaralhados
#stratify - realiza uma divisão justa entre os dados de treino/teste
# y = 1500 cancelaram | 1500 permaneceram

print("\n Dados processados.")

#ETAPA 4: TREINAMENTO DO MODELO E PREVISÃO DE DADOS
#4.1 criação do pipeline
modelo_churn = Pipeline ([
    ('padronizador', StandardScaler()),
    ('classificador', RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,#exige no mínimo 3 amostragens com 3 dados variáveis da nossa tabela
        random_state=42,
        n_jobs=-1#quantidade de núcleos utilizada pela máquina (-1 indica que todos os núcleos do processador estão sendo utilizados)
    )),
])
#4.2 comando fit (treinar/ajustar)
modelo_churn.fit(X_train, y_train) #usa o padronizador e o classificador nesse conjunto apenas

#4.3 comando predict (prever)
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:,1]
#não cancelar (0) | cancelar (1)
#0.3              | 0.7
#[:,1] quer dizer "pegue só a coluna de indice 1 e guarde só a probabilidade de cancelamento"

#ETAPA 5: DEPLOY (SALVANDO O TRABALHO)
joblib.dump(modelo_churn, 'modelo_churn_v1.pkl')
print("Modelo de ML salvo com sucesso.")