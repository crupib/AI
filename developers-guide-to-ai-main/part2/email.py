def get_email_domain(email: str) -> str:
	return email.split('@')[1]
print(get_email_domain("info@focus.dev"))
