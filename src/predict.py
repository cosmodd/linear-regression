from common import read_thetas, estimate_price

def main():
	value = None
	while value == None:
		try:
			value = int(input('Mileage: '))
		except:
			print('Invalid value, please enter a valid number')

	thetas = read_thetas()
	estimate = estimate_price(value, thetas)

	print(f'Estimated price for your car: {estimate}')

if __name__ == '__main__':
	main()