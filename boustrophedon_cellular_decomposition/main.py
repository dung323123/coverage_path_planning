import bcd
import numpy as np
import cv2


if __name__ == '__main__':
    
    # Read the original data
    original_map = cv2.imread("./data/Obstacle.png")
      
    # We need binary image
    # 1's represents free space while 0's represents objects/walls
    if len(original_map.shape) > 2:
        print("Map image is converted to binary")
        single_channel_map = original_map[:, :, 0]
        _,binary_map = cv2.threshold(single_channel_map,127,1,cv2.THRESH_BINARY)

    # ===== THAY ĐỔI KÍCH THƯỚC TỪ CELL =====
    cell_size = 20
    new_height = binary_map.shape[0] // cell_size
    new_width = binary_map.shape[1] // cell_size
    # Resize ảnh để map về theo đơn vị cell
    binary_map_resized = cv2.resize(binary_map, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
    # Save the binary map as text file
    np.savetxt('./data/binary_map.txt', binary_map_resized, fmt='%d')
    print("Binary map saved to ../data/binary_map.txt")
    
    # Call The Boustrophedon Cellular Decomposition function
    cells=bcd.Boustrophedon_Cellular_Decomposition(binary_map_resized)
    bcd.plt.figure(figsize=(6, 6))
    bcd.plt.imshow(binary_map_resized, cmap="gray")

    end_point, path, length = bcd.Boustrophedon_path(
        cell=cells[1],
        start_position=(3,0),
        robot_radius=0,
        plot=True,
        color="blue",
        width=2
    )

    print("Path:", path)
    print("End: ", end_point)
    print("Length:", length)
    bcd.plt.show()
    



    