# Team Silver (Stock Price Analysis)


## Contributing

- Yilin Wang (yilinw)
- Hao Li (haoli3)
- Vito Guan (shengzhg)
- Shariff Bin Sarip Abidinsa (sbinsari)

## Setting Up a Virtual Environment

It is recommended to use a virtual environment to manage dependencies.

1. Navigate to your project directory:

    ```bash
    cd /path/to/project-folder
    ```

2. Create a virtual environment:

    ```bash
    python -m venv venv
    ```

3. Activate the virtual environment:

    - On **Windows**:

        ```bash
        .\venv\Scripts\activate
        ```

    - On **macOS/Linux**:

        ```bash
        source venv/bin/activate
        ```

> Proceed to install the required packages.

## Package Installation

Use the package manager [pip](https://pip.pypa.io/en/stable/) to install the packages listed in __requirements.txt__ via terminal.

```bash
pip install -r requirements.txt
```
## Setting Up API Keys

This project uses several external APIs, which require API keys to be set as environment variables. You can store these keys in a `.env` file or set them directly in your shell environment.

### Required API Keys

- `ALPHA_VANTAGE_KEY` — [Alpha Vantage API](https://www.alphavantage.co/support/#api-key)
- `NEWSAPI_KEY` — [NewsAPI](https://newsapi.org/register)
- `SEC_USER_AGENT` — A user agent string identifying yourself to the SEC (e.g., `"Your Name your.email@example.com"`). Required for SEC EDGAR scraping.

### Using a `.env` file

Add your API keys (as well as your information for the SEC scraping) to the `.env` file in the root of your project directory with the following content:

```dotenv
ALPHA_VANTAGE_KEY=your_alpha_vantage_key_here
NEWSAPI_KEY=your_newsapi_key_here
SEC_USER_AGENT=Your Name your.email@example.com
```

## How to Run

- Make sure your working directory is set to the project folder
- Run the following script in your terminal

```bash
streamlit run app.py
```
