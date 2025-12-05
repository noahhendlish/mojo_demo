CXX = g++-15
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp
LDFLAGS = -fopenmp
TARGET = matmul_cpp
SRC = matmul.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
