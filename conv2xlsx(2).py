import pandas as pd
from openpyxl import Workbook # Create and manipulate Excel files
import re # String operations and regular expressions
import pickle # object serialization and deserialization


def main(file_type='Content', input_file='data/Review_top423_item.csv'):
    # read pickle file
    with open(f'{file_type.lower()}_intermediate.pickle', 'rb') as f:
        # The protocol version used is detected automatically, so we do not have to specify it.
        data = pickle.load(f)[1:]

    # Display total number of samples to be processed
    print("Num of samples: ", len(data))

    results = [] # Initialize list to store parsed results

    # Iterate through each processed review line
    for i, line in enumerate(data):
        if i == 7395:
            print() # Debug breakpoint at specific index

        if line is None: # Skip entries that were filtered out during API processing
            continue

        cols = line.split("|") # Split line into columns using pipe delimiter
        if len(cols) != 6:
            print("errors extra |", line) # Verify line has correct number of columns (5 original + 1 API response)
            continue

        raw_msg = cols[-1] # Extract ChatGPT's response from the last column

        aster_type = False # Flag to track which response format ChatGPT used
        m = re.search(r': *(".*")', raw_msg) # Attempt to locate translated text using standard quote format
        if m is None: # Handle cases where standard format wasn't found
            if "**Translation:**" in raw_msg: # If contains “**Translation:**”
                aster_type = True # set aster_type as True
                m = re.search(r'.*\*\*Translation:\*\*(.*?)\*\*', raw_msg) #
                if m is None: # If translation still can't be extracted, keep original data
                    results.append(cols) # append it to the results list
                    continue
            else:  # No recognizable translation format found, preserve original with index
                cols = [i] + cols
                results.append(cols) # append it to the results list
                continue

        if len(m.groups()) < 1: # Verify regex captured at least one group
            cols = [i] + cols
            results.append(cols)
            continue

        cols = cols[:-1] # Remove the raw API response column (will be replaced with parsed data)

        trans = m.group(1) # Extract the captured translation text
        cols.append(trans) # Add translation as a new column

        if aster_type: # IF aster_type = True
            raw_msg = raw_msg.split("**")[-1] # split by ** and take final segment
        else: # If aster_type = False
            raw_msg = re.split(r': *(".*")', raw_msg)[-1] # split after translation and take remainder

        kws = re.findall(r'(?:(?:\d\. *)|(?:- ))(.*?): (.*?)\s', raw_msg) # Extract all aspect-sentiment pairs (formats: "1. Aspect: Sentiment" or "- Aspect: Sentiment")
        for kw in kws:
            if kw[1] != "Positive" and kw[1] != "Negative": # Keep only Positive and Negative sentiments, exclude Neutral
                continue

            nw = (re.sub("\(.*\)", '', kw[0]), kw[1]) # Remove parenthetical clarifications from aspect names
            cols.extend(nw) # Add processed row to results

        cols = [i] + cols
        results.append(cols)

    results = pd.DataFrame(results) # Convert list of results into DataFrame
    review = pd.read_csv(input_file, sep='|') # Load original review dataset

    # Extract specified column type (Content or Comment) with index
    review_content_comment = review[[file_type]].reset_index()

    # Select only aspect-sentiment columns (from column 7 onward)
    # Columns 0-6 contain: index, SKU, date, rating, original text, translation
    results_additional_cols = results.iloc[:, 7:]
    results_additional_cols['index'] = results.iloc[:, 0] # Add index column for joining

    # # Perform left join to combine original reviews with extracted aspects
    merged_df = pd.merge(review_content_comment, results_additional_cols, on='index', how='left')

    # Remove index column from final output
    merged_df = merged_df.drop('index', axis=1)

    # Export final dataset to CSV file
    merged_df.to_csv(f'data/{file_type.lower()}_aspect_result.csv', index=True)


if __name__ == '__main__':
    # main(file_type='Content', input_file='data/Review_top423_item.csv')
    # main(file_type='Comment', input_file='data/Review_top423_item.csv')
    main(file_type='Content', input_file='data/Review_top423_item.csv')
    main(file_type='Comment', input_file='data/Review_top423_item.csv')