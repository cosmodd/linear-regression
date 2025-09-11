import csv
import os

dirname = os.path.dirname(__file__)
values_file_path = os.path.join(dirname, '../data/values.csv')
data_file_path = os.path.join(dirname, '../data/data.csv')

def read_data():
	columns = []
	values = []

	with open(data_file_path, 'r') as csvfile:
		lines = csv.reader(csvfile, delimiter=',')
		columns = next(lines)
		values = [[] for _ in columns]

		for row in lines:
			for i, value in enumerate(row):
				values[i].append(float(value))

	return columns, values

def read_thetas():
	with open(values_file_path, 'r') as file:
		reader = csv.reader(file, delimiter=',')
		thetas = next(reader)
	return [float(theta) for theta in thetas]

def save_thetas(values):
	with open(values_file_path, 'w') as file:
		writer = csv.writer(file, delimiter=',')
		writer.writerow(values)

def estimate_price(mileage, thetas):
	intercept, slope = thetas
	return intercept + slope * mileage

def calculate_error(x_values, y_values, thetas):
	num_samples = len(x_values)

	sum = 0
	for x, y in zip(x_values, y_values):
		sum += (estimate_price(x, thetas) - y)**2

	return sum / num_samples

def calculate_percentage_error(x_values, y_values, thetas):
	num_samples = len(x_values)
	sum = 0

	for x, y in zip(x_values, y_values):
		sum += abs((estimate_price(x, thetas) - y) / y)

	return sum * 100 / num_samples