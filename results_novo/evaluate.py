import pandas as pd
import numpy as np
import pingouin as pg
import glob
import os

def analisar_respostas_gamefulquest():
    """
    Processa todos os arquivos CSV de respostas do GamefulQuest em um diretório,
    calcula as métricas de Média e Desvio Padrão para cada construto e
    imprime um resumo final.
    """
    # 1. Encontrar e carregar todos os arquivos CSV no diretório atual.
    # O glob.glob('*.csv') encontra todos os arquivos que terminam com .csv
    arquivos_csv = glob.glob('*.csv')
    if not arquivos_csv:
        print("Nenhum arquivo .csv encontrado no diretório.")
        print("Por favor, coloque este script na mesma pasta que os seus arquivos de respostas.")
        return

    lista_dataframes = [pd.read_csv(arquivo) for arquivo in arquivos_csv]
    for i, arquivo in enumerate(arquivos_csv):
        df = pd.read_csv(arquivo)
        df['participante_id'] = i  # Esta é a coluna chave para agrupar
        lista_dataframes.append(df)

    dados_completos = pd.concat(lista_dataframes, ignore_index=True)

    dados_completos.drop_duplicates(subset=['participante_id', 'id'], keep='first', inplace=True)


    # 2. Mapeamento dos Construtos para os IDs das perguntas.
    #    ATENÇÃO: Este mapeamento é uma suposição baseada em versões
    #    comuns do questionário com 3 perguntas por construto.
    #    **VERIFIQUE E AJUSTE ESTES NÚMEROS** para corresponderem
    #    exatamente ao seu questionário.
    construtos_map = {
        'Conquista': [1, 2, 3, 4, 5, 6, 7, 8],
        'Desafio': [9, 10, 11, 12, 13, 14, 15, 16],
        'Competição': [17, 18, 19, 20, 21, 22, 23],
        'Condução': [24, 25, 26, 27, 28, 29, 30],
        'Imersão': [31, 32, 33, 34, 35, 36, 37, 38, 39],
        'Ludicidade': [40, 41, 42, 43, 44, 45, 46, 47, 48],
        'Experiência Social': [49, 50, 51, 52, 53, 53, 55, 56]
    }

    # 3. Calcular as métricas para cada construto.
    resultados = []
    for nome_construto, ids in construtos_map.items():
        # Filtra o DataFrame para obter apenas as linhas com os IDs do construto atual
        dados_construto = dados_completos[dados_completos['id'].isin(ids)]
        notas_construto = dados_construto['nota']

        # Calcula a média e o desvio padrão se houver dados
        if not notas_construto.empty:
            media = notas_construto.mean()
            desvio_padrao = notas_construto.std()
            skewness = notas_construto.skew()
            kurtosis = notas_construto.kurt()
            
            dados_wide = dados_construto.pivot(
                index='participante_id', columns='id', values='nota'
            ).dropna()

            cronbach_alpha = np.nan
            # print(dados_wide.head())
            # print(dados_wide.shape[1], dados_wide.empty)
            if dados_wide.shape[1] >= 2 and not dados_wide.empty:
                alpha_result = pg.cronbach_alpha(data=dados_wide)
                cronbach_alpha = alpha_result[0]

            resultados.append({
                'Construto': nome_construto,
                'Média': media,
                'Desvio Padrão': desvio_padrao,
                'Skewness': skewness,
                'Kurtosis': kurtosis,
                'Alpha': cronbach_alpha
            })

    # 4. Criar e formatar o resumo final.
    if not resultados:
        print("Não foi possível calcular os resultados. Verifique o mapeamento de IDs e o conteúdo dos arquivos CSV.")
        return

    resumo_df = pd.DataFrame(resultados)
    resumo_df = resumo_df.sort_values(by='Média', ascending=False).reset_index(drop=True)

    format_cols = ['Média', 'Desvio Padrão', 'Skewness', 'Kurtosis', 'Alpha']
    for col in format_cols:
        resumo_df[col] = resumo_df[col].map('{:.2f}'.format)

    # 5. Imprimir o resumo formatado.
    print("===================================================================================")
    print("                   Resumo da Análise Avançada - GamefulQuest")
    print("===================================================================================")
    print(f"\nTotal de Respostas Analisadas: {len(arquivos_csv)}\n")
    print(resumo_df.to_string())
    print("\n===================================================================================")
    print("Interpretação das Novas Métricas:")
    print("- Skewness: Assimetria da distribuição das notas. Próximo de 0 é simétrico.")
    print("            < 0 (negativa): A maioria das notas se concentra nos valores mais altos (bom sinal!).")
    print("- Kurtosis: 'Achatamento' da curva de distribuição. Próximo de 0 é normal.")
    print("            > 0 (leptocúrtica): Curva mais 'pontuda', pouca variação nas notas.")
    print("- Alpha (de Cronbach): Confiabilidade/consistência interna das perguntas do construto.")
    print("            > 0.70 é geralmente considerado aceitável/bom.")
    print("===================================================================================")

# Executar a função de análise
if __name__ == "__main__":
    analisar_respostas_gamefulquest()