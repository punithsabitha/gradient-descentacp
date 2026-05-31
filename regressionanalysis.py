from numpy import array
from matplotlib import pyplot
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# training data
X = array([0,1,2,3,4,5,6,7,8,9]).reshape(-1,1)
y = array([0,0.5,1,1.5,2,2.5,3,3.5,4,4.5])

# create model
model = LinearRegression()

# train model
model.fit(X,y)

# predict values
pred = model.predict(X)

# calculate error
mse = mean_squared_error(y,pred)
r2 = r2_score(y,pred)

print("MSE =", mse)
print("R2 =", r2)

# plot graph
pyplot.scatter(X,y)
pyplot.plot(X,pred)
pyplot.title("Regression Graph")
pyplot.show()