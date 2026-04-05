import os
from uuid import uuid4
from flask import Flask, request, render_template, send_from_directory
import pandas as pd
import seaborn as sns
import cv2
import random as rand
import mysql.connector
from PIL import Image
from pylab import *
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import *
from tensorflow.keras.models import *
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications.inception_v3 import preprocess_input
from sklearn.model_selection import train_test_split
import numpy as np

from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
app = Flask(__name__)
# app = Flask(__name__, static_folder="images")

APP_ROOT = os.path.dirname(os.path.abspath(__file__))

classes = ['System predicted disease as Beta-thalassemia','System predicted disease as Down syndrome','System predicted disease as Hyperthyroidism','System predicted disease as Leprosy']

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/user")
def user():
    return render_template("user.html")

@app.route('/registration')
def registration():
    return render_template("ureg.html",msg='Successfully Registered!!')
@app.route('/adminhome')
def adminhome():
    return render_template("adminhome.html",msg='Successfully Registered!!')

@app.route('/admin')
def admin():
    return render_template("admin.html",msg='Successfully Registered!!')

@app.route('/adminlog',methods=['POST', 'GET'])
def adminlog():

    if request.method == "POST":
        username = request.form['uname']
        password1 = request.form['pass']
        if username == 'admin' and password1 == 'admin' :
            return render_template('adminhome.html', msg="Login Success")
        else:
            return render_template('admin.html', msg="Login Failure!!!")

    return render_template('admin.html')

@app.route("/about")
def about():
    return render_template("about.html")


@app.route('/userlog',methods=['POST', 'GET'])
def userlog():
    global name, name1
    global user
    if request.method == "POST":

        email = request.form['email']
        password1 = request.form['pass']
        print('p')
        mydb = mysql.connector.connect(host="localhost", user="root", passwd="", database="facial_diagnosis")
        cursor = mydb.cursor()
        sql = "select * from ureg where email='%s' and pass='%s'" % (email, password1)
        print('q')
        x = cursor.execute(sql)
        print(x)
        results = cursor.fetchall()
        print(results)
        if len(results) > 0:
            print('r')
            # session['user'] = username
            # session['id'] = results[0][0]
            # print(id)
            # print(session['id'])
            return render_template('userhome.html', msg="Login Success")
        else:
            return render_template('user.html', msg="Login Failure!!!")

    return render_template('user.html')


@app.route('/uregback',methods=['POST','GET'])
def uregback():
    if request.method=='POST':
        name=request.form['name']
        email=request.form['email']
        pwd=request.form['pass']
        addr=request.form['addr']
        ph=request.form['ph']
        dob=request.form['dob']
        gender=request.form['gender']

        mydb = mysql.connector.connect(
            host="localhost",
            user="root",
            passwd="",
            database="facial_diagnosis"
        )
        mycursor = mydb.cursor()

        sql = "INSERT INTO ureg (name,email,pass,dob,addr,ph,gender) VALUES (%s,%s, %s,%s,%s,%s,%s)"
        val = (name,email,pwd,dob,addr,ph,gender)
        mycursor.execute(sql, val)
        mydb.commit()
    return render_template('user.html',msg="registered successfully")
    print("Successfully Registered")

@app.route('/userhome')
def userhome():
    return render_template("userhome.html",msg='Successfully logined!!')


@app.route('/upload1')
def upload1():
    return render_template("upload.html")

@app.route("/upload", methods=["POST","GET"])
def upload():
    print('a')
    print('a')
    if request.method == 'POST':
        m = int(request.form['alg'])
        acc=pd.read_csv("Acc1.csv")

        myfile = request.files['file']
        fn = myfile.filename
        mypath = os.path.join('images/', fn)
        myfile.save(mypath)

        print("{} is the file name", fn)
        print("Accept incoming file:", fn)
        print("Save it to:", mypath)



        if m == 1:
            #new_model = load_model("alg/MobileNet.h5")

            img_path = 'Dataset\\test'
            img_size = 224
            class_names = os.listdir(img_path)

            def get_data(data_dir):
                img_data = []
                labels = []
                for label in class_names:
                    path = os.path.join(data_dir, label)
                    class_num = class_names.index(label)
                    for img in os.listdir(path):
                        try:
                            img_arr = cv2.imread(os.path.join(path, img), cv2.IMREAD_COLOR)
                            resized_arr = cv2.resize(img_arr,
                                                     (img_size, img_size))  # Reshaping images to preferred size
                            img_data.append(resized_arr)
                            labels.append(class_num)
                        except Exception as e:
                            print(e)
                return np.array(img_data), np.array(labels)

            img_data, labels = get_data(img_path)
            print(f'the shape of input image data is {img_data.shape}, labels shape is {labels.shape}')

            img_data = preprocess_input(img_data)
            img_data[0]

            labels = to_categorical(labels)
            labels[0]


            X_train, X_test, y_train, y_test = train_test_split(img_data, labels, test_size=0.2, random_state=0,
                                                                stratify=labels)
            print(f'X_train size is {X_train.shape}, X_test shape is {X_test.shape}')


            # x_train=preprocess_input(x_train)
            mobile = MobileNetV3Small(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))
            for layer in mobile.layers[:-1]:
                layer.trainable = False

            model = Sequential()
            model.add(mobile)
            model.add(Flatten())
            model.add(Dense(len(class_names), activation='softmax'))

            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

            model.summary()

            del img_data, labels

            from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
            learning_rate = ReduceLROnPlateau(monitor='val_accuracy',
                                              patience=3,
                                              verbose=1,
                                              factor=0.5,
                                              min_lr=0.0001)
            cb_early_stop = EarlyStopping(monitor='val_loss', patience=2)
            callbacks_list = [learning_rate, cb_early_stop]

        history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=64,callbacks=[callbacks_list])

        ''' plt.figure(figsize=[8, 6])
            plt.plot(history.history['accuracy'], 'r', linewidth=2.0)
            plt.plot(history.history['val_accuracy'], 'b', linewidth=2.0)
            plt.legend(['Training accuracy', 'Validation accuracy'], fontsize=18)
            plt.xlabel('Epochs ', fontsize=16)
            plt.ylabel('accuracy', fontsize=16)
            plt.title('val accuracy', fontsize=16)'''
        #test_image = image.load_img(mypath, target_size=(224, 224))
        #print(test_image)
        x1 = []
        img_1 = cv2.imread(mypath, cv2.IMREAD_COLOR)
        resized_arr_1 = cv2.resize(img_1, (img_size, img_size))  # Reshaping images to preferred size
        plt.imshow(resized_arr_1)
        x1.append([resized_arr_1])
        x1 = np.array(x1)
        x1 = preprocess_input(x1)
        x1 = x1.reshape(-1, img_size, img_size, 3)
        x1.shape
        '''test_image = image.img_to_array(test_image)
        test_image = test_image / 255
        a = acc.iloc[m - 1, 1]
        test_image = np.expand_dims(test_image, axis=0)'''
        result = model.predict(x1)
        labels_pred = np.argmax(result, axis=1)
        labels = class_names[labels_pred[0]]
        pred_results = pd.DataFrame(data=result, columns=class_names)
        prediction = classes[np.argmax(labels)]

        fig = plt.figure(figsize=(10, 8))
        sns.set_theme(style="darkgrid")
        ax = sns.barplot(data=pred_results)
        ax.set_xticklabels(class_names, rotation=90)
        ax.set_xlabel('Class')
        ax.set_ylabel('Accuracy')
        ax.set_title('Predicting class name ')
        plt.show()

    return render_template("template.html",image_name=fn, text=prediction)#,a=round(a*100,3)

@app.route('/upload/<filename>')
def send_image(filename):
    return send_from_directory("images", filename)

@app.route('/view1/<filename>')
def view1(filename):

    return send_from_directory("images", filename)

if __name__ == "__main__":
    app.run(threaded=False)


