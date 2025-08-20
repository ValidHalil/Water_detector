import customtkinter as ctk
import tensorflow as tf
import numpy as np
import os
import sys
import ctypes
from PIL import Image, ImageTk
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.applications import MobileNetV2
from keras.layers import Dense, GlobalAveragePooling2D, Dropout
from keras.models import Model


class TrainingWindow(ctk.CTkToplevel):
    def __init__(self):
        super().__init__()
        self.title("Обучение новой модели")
        self.geometry("600x400")
        self.resizable(False, False)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = 600
        window_height = 400
        self.lift()
        self.scaling_factor = ScreenCurrent.get_display_scaling()
        app_name = "WaterDetectorApp.py"
        path_app = (os.path.abspath(app_name))
        path_img = path_app.replace(app_name, "")
        self.iconbitmap(path_img + "img/logo.ico")
        xlen = int((screen_width - window_width * self.scaling_factor) // 2)
        ylen = int((screen_height - window_height * self.scaling_factor) // 2)
        self.geometry(f"+{xlen}+{ylen}")
        self.attributes("-alpha", 0.96)
        self.text_box = ctk.CTkTextbox(self, width=580, height=380)
        self.text_box.pack(padx=10, pady=10, fill="both", expand=True)

    def add_message(self, message):
        self.text_box.insert("end", message + "\n")
        self.text_box.see("end")
        self.update()


class ScreenCurrent():
    def __init__(self):
        super().__init__()

    @staticmethod
    def get_display_scaling():
        try:
            if sys.platform == "win32":
                if ctypes.windll.shcore.SetProcessDpiAwareness(2) != 0:
                    pass
                else:
                    ctypes.windll.user32.SetProcessDPIAware()
            hwnd = 0
            hdc = ctypes.windll.user32.GetDC(hwnd)
            dpi_x = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)
            ctypes.windll.user32.ReleaseDC(hwnd, hdc)
            scaling = dpi_x / 96.0
            return scaling
        except Exception as e:
            print(f"Error getting display scaling: {e}")
            return 1.0


class WaterDetectorApp(ctk.CTk):
    def __init__(self):

        # Настройки окна
        super().__init__()
        self.title("WaterDetectorApp")
        self.geometry("400x585")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = 400
        window_height = 585
        self.resizable(False, False)
        self.lift()
        self.scaling_factor = ScreenCurrent.get_display_scaling()
        app_name = "WaterDetectorApp.py"
        path_app = (os.path.abspath(app_name))
        path_img = path_app.replace(app_name, "")
        self.iconbitmap(path_img + "img/logo.ico")
        xlen = int((screen_width - window_width * self.scaling_factor) // 2)
        ylen = int((screen_height - window_height * self.scaling_factor) // 2)
        self.geometry(f"+{xlen}+{ylen}")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.main_frame = ctk.CTkFrame(master=self)
        self.main_frame.grid(row=1, column=1, padx=25, pady=25, sticky="nsew")
        self.main_frame.grid_rowconfigure((2), weight=1)
        self.main_frame.grid_rowconfigure((1, 3, 4, 5, 6, 7), weight=0)
        self.main_frame.grid_columnconfigure(1, weight=1)
        self.attributes("-alpha", 0.96)

        # Виджет для отображения загруженных снимков
        self.image_label = ctk.CTkLabel(self.main_frame, text="Изображение отсутствует!", fg_color="#212121", bg_color="#212121")
        self.image_label.grid(row=2, column=1, padx=25, pady=(25, 0), sticky="nsew")

        # Создание кнопок
        self.upload_button = ctk.CTkButton(
            self.main_frame,
            text="Загрузить изображение",
            command=self.upload_image,
            font=ctk.CTkFont(family=("Arial"), size=13, weight="bold")
        )
        self.upload_button.grid(row=3, column=1, padx=25, pady=(25, 10), ipady=3, sticky="nsew")
        self.analyze_button = ctk.CTkButton(
            self.main_frame,
            text="Анализировать",
            command=self.analyze_image,
            state="disabled",
            font=ctk.CTkFont(family=("Arial"), size=13, weight="bold"),
            text_color="gray84",
            fg_color="#ab590c",
            border_width=0,
            hover_color="#ab590c"
        )
        self.analyze_button.grid(row=4, column=1, padx=25, pady=(0, 25), ipady=3, sticky="nsew")

        # Создание фрейма результатов
        self.result_frame = ctk.CTkFrame(self.main_frame)
        self.result_frame.grid(row=5, column=1, padx=25, pady=(0, 25), sticky="nsew")
        self.result_frame.grid_columnconfigure(1, weight=1)

        # Результат анализа
        self.result_label = ctk.CTkLabel(
            self.result_frame,
            text="Загрузите изображение!",
            text_color="#d6d6d6",
            font=ctk.CTkFont(family=("Arial"), size=18, weight="bold")
        )
        self.result_label.grid(row=6, column=1, padx=25, pady=(25, 0), sticky="nsew")

        # Уверенность в результате
        self.confidence_label = ctk.CTkLabel(
            self.result_frame,
            text="",
            font=("Arial", 14),
        )
        self.confidence_label.grid(row=7, column=1, padx=25, pady=(0, 0), sticky="nsew")

        # Инициализация переменных
        self.current_image = None
        self.model = None
        self.training_window = None

        # Вызов метода загрузки или обучения модели
        self.load_or_train_model()

    # Метод создает новую модель или загружает уже существующую
    def load_or_train_model(self):
        try:
            if getattr(sys, 'frozen', False):
                application_path = os.path.dirname(sys.executable)
            else:
                application_path = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(application_path, "water_detector_model.keras")
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
            else:
                self.training_window = TrainingWindow()
                self.training_window.add_message("Тренировка новой модели...")
                self.train_model()
                self.training_window.add_message("Сохранение модели...")
                self.model.save(model_path)
                self.training_window.add_message("Модель успешно сохранена!")
        except Exception as e:
            error_msg = f"Ошибка при загрузке/создании модели: {str(e)}"
            print(error_msg)
            if self.training_window:
                self.training_window.add_message(error_msg)
            raise

    # Метод обучения новой модели
    def train_model(self):
        self.training_window.add_message("Начинаем подготовку данных...")
        X = []  # Список для массивов NumPy, представляющих изображения
        y = []  # Список для меток

        # Загрузка изображений с водоёмами
        water_dir = os.path.join("datasets", "with water")
        self.training_window.add_message("Загрузка изображений с водой...")
        for img_name in os.listdir(water_dir):
            img_path = os.path.join(water_dir, img_name)
            try:
                img = Image.open(img_path)
                img = img.resize((224, 224))
                img_array = np.array(img) / 255.0
                X.append(img_array)
                y.append(1)
            except Exception as e:
                self.training_window.add_message(f"Ошибка загрузки изображения {img_path}: {e}")

        # Загрузка изображений без водоёмов
        no_water_dir = os.path.join("datasets", "without water")
        self.training_window.add_message("Загрузка изображений без воды...")
        for img_name in os.listdir(no_water_dir):
            img_path = os.path.join(no_water_dir, img_name)
            try:
                img = Image.open(img_path)
                img = img.resize((224, 224))
                img_array = np.array(img) / 255.0
                X.append(img_array)
                y.append(0)
            except Exception as e:
                self.training_window.add_message(f"Ошибка загрузки изображения {img_path}: {e}")

        self.training_window.add_message("Подготовка данных для обучения...")
        X = np.array(X)
        y = np.array(y)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

        # Аугментация данных
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        # Transfer learning с использованием MobileNetV2
        self.training_window.add_message("Инициализируем архитектуру модели...")
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        predictions = Dense(1, activation='sigmoid')(x)
        self.model = Model(inputs=base_model.input, outputs=predictions)

        for layer in base_model.layers:
            layer.trainable = False

        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        self.training_window.add_message("Начинаем начальный этап обучения...")
        batch_size = 32
        self.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            epochs=15,
            validation_data=(X_test, y_test),
            verbose=0,
            callbacks=[TrainingCallback(self.training_window)]
        )

        self.training_window.add_message("Начинаем этап тонкой настройки...")
        for layer in base_model.layers[-30:]:
            layer.trainable = True
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        self.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            epochs=10,
            validation_data=(X_test, y_test),
            verbose=0,
            callbacks=[TrainingCallback(self.training_window)]
        )

        # Оценка модели на тестовой выборке
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        self.training_window.add_message(f"Точность на тестовой выборке: {accuracy:.4f}")
        self.training_window.add_message(f"Потери на тестовой выборке: {loss:.4f}")

    # Метод загрузки изображений для анализа
    def upload_image(self):
        file_path = ctk.filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )
        if file_path:
            try:
                self.current_image = Image.open(file_path)
                display_image = self.current_image.copy()
                display_image.thumbnail((300, 300))
                photo = ImageTk.PhotoImage(display_image)
                self.image_label.configure(image=photo, text="", fg_color="#2b2b2b", bg_color="#2b2b2b")
                self.image_label.image = photo
                self.analyze_button.configure(state="normal", text_color="#d6d6d6", fg_color="#de710b")
                self.result_label.configure(text="Начните анализ!", text_color="#d6d6d6")
                self.result_label.grid(row=6, column=1, padx=25, pady=(25, 0), sticky="nsew")
                self.confidence_label.grid(row=7, column=1, padx=25, pady=(0, 0), sticky="nsew")
                self.confidence_label.configure(text="")
            except:
                self.result_label.configure(text=f"Ошибка загрузки!")
                self.result_label.grid(row=6, column=1, padx=25, pady=(25, 0), sticky="nsew")
                self.confidence_label.grid(row=7, column=1, padx=25, pady=(0, 0), sticky="nsew")
                self.result_label.configure(text_color="#d6d6d6")
                self.confidence_label.configure(text="")

    # Метод для анализа изображений
    def analyze_image(self):
        if self.current_image and self.model:
            try:
                self.result_label.grid(row=6, column=1, padx=25, pady=(10, 5), sticky="nsew")
                self.confidence_label.grid(row=7, column=1, padx=25, pady=(0, 10), sticky="nsew")

                # Предварительная обработка изображения
                img = self.current_image.resize((224, 224))
                img_array = np.array(img) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                # Прогноз
                prediction = self.model.predict(img_array, verbose=0)[0][0]

                # Отображение результатов
                if prediction > 0.5:
                    result = "ВОДОЁМ ОБНАРУЖЕН"
                    confidence = f"Уверенность: {prediction:.2%}"
                    self.result_label.configure(text=result, text_color="green")
                else:
                    result = "ВОДОЁМ НЕ ОБНАРУЖЕН"
                    confidence = f"Уверенность: {1 - prediction:.2%}"

                    self.result_label.configure(text=result, text_color="red")
                self.confidence_label.configure(text=confidence)

            except Exception as e:
                self.result_label.configure(text="Ошибка анализа!", text_color="#d6d6d6")
                self.result_label.grid(row=6, column=1, padx=25, pady=(25, 0), sticky="nsew")
                self.confidence_label.grid(row=7, column=1, padx=25, pady=(0, 0), sticky="nsew")

    def run(self):
        self.mainloop()


class TrainingCallback(tf.keras.callbacks.Callback):
    def __init__(self, training_window):
        super().__init__()
        self.training_window = training_window

    def on_epoch_end(self, epoch, logs=None):
        if logs:
            message = f"Epoch {epoch + 1} - loss: {logs.get('loss'):.4f}, accuracy: {logs.get('accuracy'):.4f}, val_loss: {logs.get('val_loss'):.4f}, val_accuracy: {logs.get('val_accuracy'):.4f}"
            self.training_window.add_message(message)


if __name__ == "__main__":
    app = WaterDetectorApp()
    app.run()