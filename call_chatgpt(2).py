import re # String operations and regular expressions
import backoff # Handle retry logic with exponential backoff
import openai # Call OpenAI API
import httpx # Handle HTTP requests and timeouts
import pickle # Object serialization and deserialization
from mpire import WorkerPool # Parallel processing with multiple workers


#MODEL_TYPE = "gpt-3.5-turbo"
MODEL_TYPE = "gpt-4o" # OpenAI model to use for API calls

# Only call ChatGPT for these samples, set 0 for no limit
NUM_SAMPLES = 0

# Number of concurrent calls to openai api, large number typically means higher speed but at a cost of more resource
NUM_WORKERS = 32

# Process specific SKU only, set "" for all SKU
TARGET_SKU = ""

# Number of columns in data
DATA_COL_CNT = 5

# Index of content column for first processing pass
CONTENT_COL_IDX_1 = 3
# Index of comment column for second processing pass
CONTENT_COL_IDX_2 = 4


@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APITimeoutError))
def completions_with_backoff(client, **kwargs):
    # Use the exponential backoff strategy to handle API rate limiting and timeout errors
    return client.chat.completions.create(**kwargs)

def init_func(worker_state):
    # Initialize a client for each worker
    worker_state['client'] = openai.OpenAI(api_key="please insert your openai key", timeout=httpx.Timeout(timeout=60.0, connect=5.0))


def call_chatgpt_api1(worker_state, line):
    # If TARGET_SKU is specified and line doesn't contain it, skip this line
    if len(TARGET_SKU) > 0 and TARGET_SKU not in line:
        return None

    cols = line.split('|') # Split line by pipe delimiter to get individual columns
    if len(cols) != DATA_COL_CNT: # If the number of columns doesn't match expected count, skip this line
        return None

    sent = cols[CONTENT_COL_IDX_1] ## Extract the comment content from the specified column index
    if len(sent) < 10: # If comment is too short (less than 10 characters), skip this line
        return None

    msg = [
        {"role": "system", "content": "You are a helpful assistant. Please process information like a German whose language with fewer highly positive expression. Therefore, what sounds quite neutral, to a German would sound rather positve. So aspects right at the edge would be more often counted as positive."},
        {"role": "user", "content": sent},
        {"role": "user", "content": "Translate it then print property names that are discussed in the review with sentiment polarity as a list of format X:X"}
    ]

    ret = completions_with_backoff(worker_state['client'], model=MODEL_TYPE, temperature=0.1, messages=msg) # Call OpenAI API with backoff retry logic
    rcontent = ret.choices[0].message.content # Extract the response content from API result

    rcontent = rcontent.replace('\n', ' ') # Replace newline characters with spaces for consistent formatting

    return line + "|" + rcontent # Return original line concatenated with API response, separated by pipe


def call_chatgpt_api2(worker_state, line):
    # If TARGET_SKU is specified and line doesn't contain it, skip this line
    if len(TARGET_SKU) > 0 and TARGET_SKU not in line:
        return None

    cols = line.split('|')
    if len(cols) != DATA_COL_CNT:
        return None

    sent = cols[CONTENT_COL_IDX_2]
    if len(sent) < 10:
        return None

    msg = [
        {"role": "system", "content": "You are a helpful assistant. Please process information like a German whose language with fewer highly positive expression. Therefore, what sounds quite neutral, to a German would sound rather positve. So aspects right at the edge would be more often counted as positive."},
        {"role": "user", "content": sent},
        {"role": "user", "content": "Translate it then print property names that are discussed in the review with sentiment polarity as a list of format X:X"}
    ]

    ret = completions_with_backoff(worker_state['client'], model=MODEL_TYPE, temperature=0.1, messages=msg)
    rcontent = ret.choices[0].message.content

    rcontent = rcontent.replace('\n', ' ')

    return line + "|" + rcontent


def main():
    with open("data/Review_top423_item.csv", "rb") as f:
        data = f.read()
    # Decode data and ignore any encoding errors
    dstr = data.decode(errors="ignore")
    # Remove all double quote characters from the data
    nstr = dstr.replace('"', '')
    # Remove carriage returns and newline characters
    estr = nstr.replace('\r\n', '').replace('\n', '')

    # # Remove multiple consecutive commas (up to 100 iterations to handle extreme cases)
    for i in range(100):
        estr = estr.replace(',,', '')

    # Use regex to remove sequences of 2-200 consecutive commas
    fstr = re.sub(",{2,200}", '', estr)

    rstr = re.sub("(E\d{7}\|)", r'\n\1', fstr)

    # # Split the processed string into a list of lines
    lstr = rstr.split('\n')

    # Limit number of samples if NUM_SAMPLES is set, otherwise process all
    lstr = lstr[:NUM_SAMPLES] if NUM_SAMPLES != 0 else lstr

    results = []
    # First processing pass for column index 3
    with WorkerPool(n_jobs=NUM_WORKERS, use_worker_state=True) as pool:
        for i, ret in enumerate(pool.imap(call_chatgpt_api1, lstr, worker_init=init_func, progress_bar=True)):
            results.append(ret)

        print(len(results))
        print(results)
        # Save intermediate results to pickle file for backup/inspection
        with open('content_intermediate.pickle', 'wb') as f:
            pickle.dump(results, f, pickle.HIGHEST_PROTOCOL)

    results = []
    # Create another worker pool for the second pass
    with WorkerPool(n_jobs=NUM_WORKERS, use_worker_state=True) as pool:
        for i, ret in enumerate(pool.imap(call_chatgpt_api2, lstr, worker_init=init_func, progress_bar=True)):
            results.append(ret)

        print(len(results))
        print(results)
        # Save intermediate results to pickle file for backup/inspection
        with open('comment_intermediate.pickle', 'wb') as f:
            pickle.dump(results, f, pickle.HIGHEST_PROTOCOL)


if __name__ == '__main__':
    main()
