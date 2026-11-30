import pandas as pd

def df_to_markdown(df: pd.DataFrame) -> str:
    """Simple pure-Python markdown table generator without tabulate dependency."""
    headers = list(df.columns)
    col_widths = {h: max(len(str(h)), max((len(str(v)) for v in df[h]), default=0)) for h in headers}
    
    header_line = "| " + " | ".join(str(h).ljust(col_widths[h]) for h in headers) + " |"
    sep_line = "| " + " | ".join("-" * col_widths[h] for h in headers) + " |"
    
    rows = []
    for _, row in df.iterrows():
        row_line = "| " + " | ".join(str(row[h]).ljust(col_widths[h]) for h in headers) + " |"
        rows.append(row_line)
        
    return "\n".join([header_line, sep_line] + rows)
