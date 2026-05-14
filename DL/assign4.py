import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, Dropout

dataset = pd.read_csv('goog.csv')
dataset.head()

# Only choosing open column
training_set = dataset[["Open"]].values
     
# scaled data
sc = MinMaxScaler(feature_range=(0,1))
training_set_scaled = scaler.fit_transform(training_set)
print(training_set_scaled)

# predicting the value from previous 10 records
x_train = []
y_train = []

for i in range(10, len(training_set_scaled)):
    x_train.append(training_set_scaled[i-10:i,0])
    y_train.append(training_set_scaled[i,0])

x_train = np.array(x_train)
y_train = np.array(y_train)

# LSTM and RNN required 3D inputs
# Format -> (samples, time_steps, features)
x_train = np.reshape(x_train,(x_train.shape[0],x_train.shape[1],1))
print(x_train.shape)

rnn_model = Sequential()

rnn_model.add(SimpleRNN(units=50,return_sequences=True,input_shape=(x_train.shape[1],1)))
rnn_model.add(Dropout(0.2))

rnn_model.add(SimpleRNN(units=50))
rnn_model.add(Dropout(0.2))

rnn_model.add(Dense(units=1))

rnn_model.compile(optimizer='adam',loss='mean_squared_error')

rnn_model.fit(x_train,y_train,epochs=100,batch_size=16)

rnn_predicted = rnn_model.predict(x_train)

rnn_predicted = scaler.inverse_transform(rnn_predicted)

real_prices = scaler.inverse_transform(y_train.reshape(-1,1))


plt.figure(figsize=(10,5))
plt.plot(real_prices,color='red',label='Real Stock Price')
plt.plot(rnn_predicted,color='green',label='LSTM Predicted Price')
plt.title('RNN Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Google Stock Price')
plt.legend()
plt.show()