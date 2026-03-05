import numpy as np
import tensorflow as tf
import tf_slim as slim
import gymnasium as gym

tf.compat.v1.disable_eager_execution()

ENV_ID = "CartPole-v1"
model_path = r"D:\Desktop\projectAI-main\projectAI-main\3\dqn_cartpole_results\dqn_cartpole_final.ckpt"  # تأكد من تحديث المسار إلى النموذج المدرب الخاص بك

env = gym.make(ENV_ID, render_mode="human")

state_size = env.observation_space.shape[0]
n_outputs = int(env.action_space.n)  # تعديل هنا: تحويل numpy.int64 إلى int

# نفس الشبكة المستخدمة في التدريب
def q_network(X, name_scope, n_outputs):
    initializer = tf.compat.v1.keras.initializers.VarianceScaling(scale=2.0)
    with tf.compat.v1.variable_scope(name_scope):
        net = slim.fully_connected(X, 128, activation_fn=tf.nn.relu)
        net = slim.fully_connected(net, 128, activation_fn=tf.nn.relu)
        output = slim.fully_connected(net, int(n_outputs), activation_fn=None)  # تعديل هنا أيضًا
    return output

tf.compat.v1.reset_default_graph()

X = tf.compat.v1.placeholder(tf.float32, shape=(None, state_size))

q_values = q_network(X, "mainQ", n_outputs)

saver = tf.compat.v1.train.Saver()

with tf.compat.v1.Session() as sess:
    saver.restore(sess, model_path)

    for episode in range(5):
        state = env.reset()[0]
        done = False
        total_reward = 0

        while not done:
            q_vals = sess.run(q_values, feed_dict={X: state.reshape(1,-1)})
            action = np.argmax(q_vals[0])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward

        print("Episode reward:", total_reward)

env.close()