# load the dataset
import pandas as pd

root_path = './'
file_path = 'data_preparation/Artikelrezensionen_EW_2018_2023.csv'

review = pd.read_csv(file_path, delimiter='|')

# Keep the specified columns
cols = ['SKU', 'Date of Review', 'Points', 'Content', 'Comment']
review = review[cols]

# rename column 'Date of Review' to 'review_date'
review.rename(columns={'Date of Review': 'review_date'}, inplace=True)

# Drop rows with any NaN values
# review = review.dropna()

# Convert review_date to datetime format
# review['review_date'] = pd.to_datetime(review['review_date'])
review['review_date'] = pd.to_datetime(review['review_date'], format= 'mixed')
# # Count the number of reviews for each SKU
sku_review_counts = review['SKU'].value_counts()

# # Get the top 423 SKUs with the most reviews
top_423_skus = sku_review_counts.nlargest(423).index

# Filter reviews to only include those for the top 423 SKUs
filtered_review = review[review['SKU'].isin(top_423_skus)]

# Sort the filtered reviews by SKU and review date in ascending order
filtered_review = filtered_review.sort_values(by=['SKU', 'review_date'])

# Reset the DataFrame index to sequential integers, dropping the old index
filtered_review = filtered_review.reset_index(drop=True)

# Save the filtered review data to a CSV file with pipe delimiter, excluding the index column
filtered_review.to_csv('data/Review_top423_item.csv', sep='|', index=False)















'''
print(review.describe())

# number of reviews
print(len(review))

# 计算不同 SKU 的个数
unique_sku_count = review['SKU'].nunique()

# 打印结果
print("不同的 SKU 个数为:", unique_sku_count)

# 计算 SKU 列的值的出现频率
sku_counts = review['SKU'].value_counts()
# 获取出现次数最多的 SKU
most_frequent_sku = sku_counts.idxmax()  # 返回计数最高的 SKU
most_frequent_count = sku_counts.max()   # 返回最高的计数值

# 打印出现次数最多的 SKU 及其次数
print(f"出现次数最多的 SKU 是 {most_frequent_sku}，共出现了 {most_frequent_count} 次。")


# 获取出现次数最多的 SKU
least_frequent_sku = sku_counts.idxmin()  # 返回计数最高的 SKU
least_frequent_count = sku_counts.min()   # 返回最高的计数值

# 打印出现次数最多的 SKU 及其次数
print(f"出现次数最少的 SKU 是 {least_frequent_sku}，共出现了 {least_frequent_count} 次。")

# 筛选出现次数大于 50 的 SKU
more_than_50 = sku_counts[sku_counts > 10]

# 计算数量
num_skus_more_than_50  = more_than_50 .count()

# 打印结果
print(f"出现次数大于50 的 SKU 共有 {num_skus_more_than_50} 个。")

# 计算包含出现次数大于 10 的 SKU 的行数
more_than_fifty = sku_counts[sku_counts > 10]
num_rows_more_than_fifty = review[review['SKU'].isin(more_than_fifty.index)].shape[0]

# 打印结果
print(f"包含出现次数大于 10 的 SKU 的行总数为: {num_rows_more_than_fifty}")

'''