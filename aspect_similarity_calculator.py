# -*- coding: UTF-8 -*-
#
# ProjectName: 属性提取
# Description: Calculate aspect similarity and aggregate review statistics by SKU and month
# Author:
import logging
from datetime import datetime
from itertools import product

import pandas as pd
import numpy as np
from gensim.models import word2vec, KeyedVectors

def cos_sim(a, b):
    """
        Calculate cosine similarity between two vectors.

        Args:
            a: First vector
            b: Second vector

        Returns:
            Cosine similarity score between -1 and 1
        """
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    cos = np.dot(a,b)/(a_norm * b_norm)
    return cos

def list2dict(data_root, content_data_aspect, comment_data_aspect):
    """
        Convert aspect lists to dictionaries with word vectors.

        This function:
        1. Loads pre-trained Word2Vec model
        2. Converts aspect terms to vector representations
        3. Handles multi-word aspects by averaging word vectors
        4. Filters out aspects with unknown words

        Args:
            data_root: Original review data (SKU, date, rating, content, comment)
            content_data_aspect: Extracted aspects from content column
            comment_data_aspect: Extracted aspects from comment column

        Returns:
            List of dictionaries containing review metadata and vectorized aspects
        """
    model = KeyedVectors.load("./model/word2vector.model")
    wv = model.wv  # wv stores the word vector of each word, similar to a dictionary, with one word corresponding to one word vector

    aspect_results = []
    for r, a, b in zip(data_root, content_data_aspect, comment_data_aspect):
        sku, review_date, points, content, comment = r

        aspect = {}
        aspect['SKU'] = sku
        aspect['review_date'] = review_date
        aspect['Points'] = points
        aspect['Content'] = content
        aspect['Comment'] = comment

        # Process content aspects starting from index 2 (skip metadata columns)
        # Iterate by 2 to get aspect-sentiment pairs
        aspect['content_aspects'] = []
        for i in range(2,len(a),2):
            if(a[i] == a[i]): # Check if value is not NaN (NaN != NaN is True in Python). nan特殊属性，nan与任何数值包括nan自己的比较都为False.这句的目的是跳过nan,不进行后面的操作
                words = []
                for w in a[i].split(): # Split multi-word aspects into individual words
                    if (w.lower() not in wv.key_to_index): # Skip if word not in vocabulary
                        break  #如果没有break,才会执行else.
                    words.append(wv[w.lower()])
                else:
                    vector = np.mean(np.stack(words), axis=0) #Average vectors for multi-word aspects
                    aspect['content_aspects'].append([a[i], a[i+1], vector])

        aspect['comment_aspects'] = []
        for i in range(2, len(b), 2):
            if (b[i] == b[i]):  # nan特殊属性，nan与任何数值包括nan自己的比较都为False.这句的目的是跳过nan,不进行后面的操作
                words = []
                for w in b[i].split():
                    if (w.lower() not in wv.key_to_index):
                        break  # 如果没有break,才会执行else.
                    words.append(wv[w.lower()])
                else:
                    vector = np.mean(np.stack(words), axis=0)
                    aspect['comment_aspects'].append([b[i], b[i + 1], vector])

        aspect_results.append(aspect)

    return aspect_results

def divide_group(data):
    """
        Group reviews by SKU and year-month.

        Args:
            data: List of review dictionaries with aspects

        Returns:
            Nested dictionary: {SKU: {year-month: [reviews]}}
        """

    group_dict = {}
    for d in data:
        SKU = d['SKU']
        date = d['review_date']
        date = datetime.strptime(date, '%Y-%m-%d %H:%M:%S.%f')
        key = date.strftime('%Y-%m')

        if SKU not in group_dict:
            group_dict[SKU] = {key: [d]}
        else:
            if key in group_dict[SKU]:
                group_dict[SKU][key].append(d)
            else:
                group_dict[SKU][key] = [d]
    return group_dict

def generate_month_list(months: list):
    """
    Generate complete list of months from min to max year.

    Args:
        months: List of year-month strings (format: 'YYYY-MM')

    Returns:
        Complete list of all months in range
    """

    dates = pd.to_datetime(months, format='%Y-%m')
    min_year = dates.min().year
    max_year = dates.max().year

    # Generate all months from January of min year to December of max year
    full_dates = pd.date_range(start=f'{min_year}-01-01', end=f'{max_year}-12-31', freq='M')
    # Convert back to string format
    full_date_list = [date.strftime('%Y-%m') for date in full_dates]

    return full_date_list

def compute_similarity(group_data, score, mode=1):
    """
        Calculate aspect similarity statistics with cumulative time window.

        This function compares aspects across reviews using cosine similarity and
        classifies pairs into 8 categories (A-H) based on similarity threshold and sentiment.

        Categories:
        - High similarity (> threshold):
          A: Both Positive, B: Both Negative, C: First Positive/Second Negative, D: First Negative/Second Positive
        - Low similarity (<= threshold):
          E: Both Positive, F: Both Negative, G: First Positive/Second Negative, H: First Negative/Second Positive

        Args:
            group_data: Nested dict {SKU: {month: [reviews]}}
            score: Cosine similarity threshold (0-1)
            mode: Comparison mode
                  1 = Compare content aspects with all previous aspects
                  2 = Compare comment aspects with all previous aspects
                  3 = Compare content and comment aspects within same reviews

        Returns:
            List of statistics for each SKU-month combination
        """
    sim_results = []
    for item in group_data:  # 对每个Item_ID进行一次遍历
        months = group_data[
            item].keys()  # key():keys()returns a list of all the available keys in the dictionary.取周 1-24
        months = list(months)
        full_month_list = generate_month_list(months)

        for month in full_month_list:
            print("SKU:", item, "month:", month)
            results = []

            index = full_month_list.index(month)
            month_list = full_month_list[:index + 1]
            for i in month_list:
                if i in months:
                    results.extend(group_data[item][i])

            pre_len = len(results)

            numA = 0
            numB = 0
            numC = 0
            numD = 0
            numE = 0
            numF = 0
            numG = 0
            numH = 0
            sum_points = 0
            content_aspect_len = 0
            comment_aspect_len = 0
            content_len = 0
            comment_len = 0

            aspects_all = []
            comparisonAspects = []

            if mode == 1:
                for i in range(pre_len):
                    points = results[i]['Points']
                    sum_points += points
                    content_aspects = results[i]['content_aspects']
                    comment_aspects = results[i]['comment_aspects']
                    content_aspect_len += len(content_aspects)
                    comment_aspect_len += len(comment_aspects)
                    content_len += isinstance(results[i]['Content'], str)
                    comment_len += isinstance(results[i]['Comment'], str)
                    comparisonAspects.extend(product(aspects_all, content_aspects))
                    aspects_all += content_aspects
                    aspects_all += comment_aspects
            if mode == 2:
                for i in range(pre_len):
                    points = results[i]['Points']
                    sum_points += points
                    content_aspects = results[i]['content_aspects']
                    comment_aspects = results[i]['comment_aspects']
                    content_aspect_len += len(content_aspects)
                    comment_aspect_len += len(comment_aspects)
                    content_len += isinstance(results[i]['Content'], str)
                    comment_len += isinstance(results[i]['Comment'], str)
                    aspects_all += content_aspects
                    comparisonAspects.extend(product(aspects_all, comment_aspects))
                    aspects_all += comment_aspects
            if mode == 3:
                for i in range(pre_len):
                    points = results[i]['Points']
                    sum_points += points
                    content_aspects = results[i]['content_aspects']
                    comment_aspects = results[i]['comment_aspects']
                    content_aspect_len += len(content_aspects)
                    comment_aspect_len += len(comment_aspects)
                    content_len += isinstance(results[i]['Content'], str)
                    comment_len += isinstance(results[i]['Comment'], str)
                    comparisonAspects.extend(product(content_aspects, comment_aspects))

            for aspect1, aspect2 in comparisonAspects:
                # left = aspects_all[i]
                left = aspect1
                left_sen = left[1] #sentiment
                left_fea = left[2] #向量

                # right = aspects_all[j]
                right = aspect2
                right_sen = right[1] #sentiment
                right_fea = right[2] #向量
                # 计算余弦相似度
                sim = cos_sim(left_fea, right_fea)

                # 根据得分进行分类
                if (sim > score):
                    if (left_sen == right_sen):
                        if (left_sen == right_sen == 'Positive'):
                            t = 'A'
                            numA += 1
                        elif (left_sen == right_sen == 'Negative'):
                            t = 'B'
                            numB += 1
                    else:
                        if (left_sen == 'Positive'):
                            t = 'C'
                            numC += 1
                        elif (left_sen == 'Negative'):
                            t = 'D'
                            numD += 1
                else:
                    if (left_sen == right_sen):
                        if (left_sen == right_sen == 'Positive'):
                            t = 'E'
                            numE += 1
                        elif (left_sen == right_sen == 'Negative'):
                            t = 'F'
                            numF += 1
                    else:
                        if (left_sen == 'Positive'):
                            t = 'G'
                            numG += 1
                        elif (left_sen == 'Negative'):
                            t = 'H'
                            numH += 1

            if (pre_len):
                avg_points = sum_points / pre_len
            else:
                avg_points = 0

            sim_results.append(
                [item, month, avg_points, content_aspect_len, comment_aspect_len,
                 content_len, comment_len, numA, numB, numC, numD, numE, numF, numG, numH])

    return sim_results


def save_sim_result(sim_results, products, filename, model_name, mode=1):
    sim_results = pd.DataFrame(sim_results)
    sim_results.columns = ['SKU', 'month', 'avg_points', 'content_aspect', 'comment_aspect', 'content_len',
                           'comment_len', 'numA', 'numB', 'numC', 'numD', 'numE', 'numF', 'numG', 'numH']

    sim_results['month'] = pd.to_datetime(sim_results['month'], format='%Y-%m')

    # 提取年份和月份
    sim_results['year'] = sim_results['month'].dt.year
    sim_results['month'] = sim_results['month'].dt.month

    unique_sku_ids = sim_results['SKU'].unique()
    products = products[products['product_number'].isin(unique_sku_ids)]
    products = products.dropna(subset=['year'])
    products[['year', 'month']] = products[['year', 'month']].astype(int)

    # final_data = pd.merge(sim_results, products, left_on=['ItemID', 'year', 'month'], right_on=['product_number', 'year', 'month'], how='left')
    final_data = pd.merge(products, sim_results, left_on=['product_number', 'year', 'month'],
                          right_on=['SKU', 'year', 'month'], how='left')
    final_data.drop('SKU', axis=1, inplace=True)

    new_order = ['product_number', 'year', 'month', 'total_quantity', 'avg_unit_price', 'avg_points',
                 'content_aspect', 'comment_aspect', 'content_len', 'comment_len',
                 'numA', 'numB', 'numC', 'numD', 'numE', 'numF', 'numG', 'numH']
    final_data = final_data[new_order]

    # 填补空值
    columns_to_fill = ['avg_points', 'content_len', 'comment_len', 'content_aspect', 'comment_aspect',
                       'numA', 'numB', 'numC', 'numD', 'numE', 'numF', 'numG', 'numH']
    final_data[columns_to_fill] = final_data[columns_to_fill].fillna(method='ffill')

    final_data.to_csv(f"result/{filename}_sim_results_{model_name}_{mode}.csv")


if __name__ == '__main__':
    # logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)
    #
    # # ====================1.训练词向量=============================================================================
    # sentences = word2vec.Text8Corpus("./data/text8")  # 加载语料
    # model = word2vec.Word2Vec(sentences, vector_size=200, window=5, min_count=5)
    # # # min-count 表示设置最低频率，默认为5，如果一个词语在文档中出现的次数小于该阈值，那么该词就会被舍弃
    # # # size代表词词向量的维度
    # #
    # model.save("./model/word2vector.model", ignore=[])

    product_path = 'data/final_aggregated_data.csv'
    top14_path = 'data/Review_top423_item.csv'
    #top14_path = 'data/test2.csv'
    content_path = 'data/content_aspect_result.csv'
    comment_path = 'data/comment_aspect_result.csv'
    model_path = "model/word2vector.model"
    mode = 3            # 对比模式

    products = pd.read_csv(product_path)

    Review_top14_item = pd.read_csv(top14_path,  sep='|')

    Review_top14_item['review_date'] = Review_top14_item['review_date'].astype(str)
    Review_top14_item = Review_top14_item.values.tolist()

    content_result_data = pd.read_csv(content_path).values.tolist()
    comment_result_data = pd.read_csv(comment_path).values.tolist()

    assert len(Review_top14_item) == len(content_result_data) == len(comment_result_data)

    # 获取word2vector的词向量
    model = KeyedVectors.load(model_path)
    aspect_result_word2vector = list2dict(Review_top14_item, content_result_data, comment_result_data)

    group_data = divide_group(aspect_result_word2vector)

    # 计算相似度统计数量
    sim_results_word2vector = compute_similarity(group_data, 0.5, mode=mode)

    save_sim_result(sim_results_word2vector, products, filename='content_comment', model_name='word2vector', mode=mode)
    pass
