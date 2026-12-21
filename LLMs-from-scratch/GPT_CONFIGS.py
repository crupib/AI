
from GPT_CONFIG_124M import GPT_CONFIG_124M

# GPT-2 Small
GPT_CONFIG_SMALL = GPT_CONFIG_124M.copy()

# GPT-2 Medium
GPT_CONFIG_MEDIUM = {
    **GPT_CONFIG_SMALL,
    "emb_dim": 1024,
    "n_layers": 24,
    "n_heads": 16
}

# GPT-2 Large
GPT_CONFIG_LARGE = {
    **GPT_CONFIG_SMALL,
    "emb_dim": 1280,
    "n_layers": 36,
    "n_heads": 20
}

# GPT-2 XL
GPT_CONFIG_XL = {
    **GPT_CONFIG_SMALL,
    "emb_dim": 1600,
    "n_layers": 48,
    "n_heads": 25
}