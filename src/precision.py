from common import read_data, read_thetas, calculate_percentage_error
import csv

def main():
	thetas = read_thetas()
	columns, [mileages, prices] = read_data()
	precision = 100 - calculate_percentage_error(mileages, prices, thetas)
	print(f'Precision of: {precision}%')

if __name__ == '__main__':
	main()