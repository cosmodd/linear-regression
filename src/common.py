import csv
import os

dirname = os.path.dirname(__file__)
values_file_path = os.path.join(dirname, '../data/values.csv')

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