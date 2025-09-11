from common import estimate_price, read_thetas, save_thetas
import matplotlib.pyplot as plt
import csv
import os

dirname = os.path.dirname(__file__)
data_file_path = os.path.join(dirname, '../data/data.csv')

def normalize_data(values):
	min_value = min(values)
	max_value = max(values)
	scale = max_value - min_value
	return [(v - min_value) / scale for v in values], min_value, max_value, scale

def normalize_thetas(thetas, x_min, x_max):
	a, b = thetas
	thetas[1] = b * (x_max - x_min)
	thetas[0] = a + b * x_min
	return thetas

def denormalize_thetas(thetas, x_min, x_max):
	a, b = thetas
	inverse_x_scale = 1 / (x_max - x_min)
	thetas[0] = a - (b * x_min) * inverse_x_scale
	thetas[1] = b * inverse_x_scale
	return thetas

def train(mileages, prices, thetas, learningRate=1e-2, iterations=1e4, animate=False):
	num_samples = len(mileages)
	inverse_num_samples = 1 / num_samples

	if animate:
		plt.ion()
		figure, (axes, axes3d) = plt.subplots(ncols=2, figsize=(100,100))
		axes.scatter(mileages, prices, color='r')
		intercept, slope = thetas
		line = axes.axline((0, intercept), slope=slope)
		axes.set_xlabel('kilometers')
		axes.set_ylabel('prices')
		axes.set_title('Price of car depending of mileage')

		# Setup 3D plot
		axes3d.remove()
		axes3d = figure.add_subplot(1, 2, 2, projection='3d', computed_zorder=False)

		# Create meshgrid for thetas
		theta0_range = np.linspace(-1_000, 10_000, 100)
		theta1_range = np.linspace(-8_000, 2_000, 100)
		T0, T1 = np.meshgrid(theta0_range, theta1_range)
		Z = np.zeros_like(T0)

		# Calculate error for each theta pair
		for i in range(T0.shape[0]):
			for j in range(T0.shape[1]):
				Z[i, j] = calculate_error(mileages, prices, [T0[i, j], T1[i, j]])

		# Plot the error surface
		axes3d.plot_surface(T0, T1, Z, cmap='gnuplot')
		# Plot current theta point'
		axes3d.scatter3D(thetas[0], thetas[1], calculate_error(mileages, prices, thetas), color='r', s=10)
		axes3d.set_xlabel('Theta 0 (intercept)')
		axes3d.set_ylabel('Theta 1 (slope)')
		axes3d.set_zlabel('Mean squared error')
		axes3d.set_title('Error Surface')

		plt.show(block=False)

	for iter in range(int(iterations)):

		sum_error_thetas = [0, 0]

		for i in range(int(num_samples)):

			prediction = estimate_price(mileages[i], thetas)
			error = prediction - prices[i]

			sum_error_thetas[0] += error
			sum_error_thetas[1] += error * mileages[i]

		thetas[0] -= learningRate * inverse_num_samples * sum_error_thetas[0]
		thetas[1] -= learningRate * inverse_num_samples * sum_error_thetas[1]

		if iter % 100 == 0:
			print(f"Iter {iter}: thetas={thetas}")

			if animate:
				intercept, slope = thetas
				line.set_xy1((0, intercept))
				line.set_slope(slope)
				axes3d.scatter(thetas[0], thetas[1], calculate_error(mileages, prices, thetas), color='r', s=10)
				figure.canvas.draw_idle()
				plt.pause(0.05)

	if animate:
		plt.ioff()
		plt.show()

	return thetas

def main():
	mileages = []
	prices = []

	with open(data_file_path, 'r') as csvfile:
		lines = csv.reader(csvfile, delimiter=',')

		# Skip headers
		next(lines)

		for row in lines:
			mileages.append(int(row[0]))
			prices.append(int(row[1]))

	scaled_mileages, mileages_min_value, mileages_max_value, _ = normalize_data(mileages)
	thetas = read_thetas()
	thetas = normalize_thetas(thetas, mileages_min_value, mileages_max_value)
	new_thetas = train(scaled_mileages, prices, thetas, animate=True)
	new_thetas = denormalize_thetas(new_thetas, mileages_min_value, mileages_max_value)
	save_thetas(new_thetas)

if __name__ == '__main__':
	main()