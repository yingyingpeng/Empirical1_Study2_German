 **IMPORTANT - CONFIDENTIAL：**
 
Artikelrezensionen_EW_2018_2023.csv is the original dataset. Due to a confidentiality agreement signed with the company, please do not share it externally and use it only for data verification purposes.

1： First, run the datapreparation.py file, which will save Review_top423_item.csv to the data folder.

2： Second, use Chatgpt API to extract product aspects and sentiment polarity from two different comment columns in German dataset.
Run call_chatgpt(2).py. The code will save content_intermediate.pickle and comment_intermediate.pickle to the same directory level.

3: Third, run conv2xlsx(2).py to extract aspects and sentiment polarity from the intermediate pickle files.  
Then merges them with the original review data.

* Output Files:*

data/content_aspect_result.csv 
data/comment_aspect_result.csv 


4: Fourth, run aspect_similarity_calculator.py to compare the aspects between content and comment.

(1): How to get 8 Review-Review interplay variables (Result table first 8 variables): 

Approach 1: Compare each content aspect against all previously accumulated aspects (including both content and comment from earlier reviews), but exclude comment aspects from the current review.
Store as review-review interplay variables.

Run  aspect_similarity_calculator.py: With score = 0.5 and mode = 1, save the results to content_comment_sim_results_word2vector_1.csv in the result folder.

using cartesian product:
    review 1: content = {a1} 
    review 2: content = {a3}, comment = {b3} 
    review 3: content = {a4, a5}, comment = {b4, b5}
    Then the previous aspects are:
        for review 2: previous_aspects = {a1} 
        for review 3: previous_aspects = {a1, a3, b3}
    Then the Cartesian product is: content * previous_aspects = {(a3, a1), (a4, a1), (a4, a3), (a4, b3), (a5, a1), (a5, a3), (a5, b3)}
    total comparison = 7

(2): How to get 8 Review-Manager interplay variables (Result table last 8 variables): 
Approach 2: Compare each content aspect against all comment aspects from the manager's comments in the same review.
Run aspect_similarity_calculator.py: With score = 0.5 and mode = 3, save the results to content_comment_sim_results_word2vector_1.csv in the result folder.

using cartesian product:
    content = {a1, a2} comment = {b1, b2} 
    Then the Cartesian product is: content * comment = {(a1, b1), (a1, b2), (a2, b1), (a2, b2)}
    total comparison = 4