clear; clc; close all;

Pattern = 'Render_Frame_<frame>_Camera_3.bmp';

i=1;
vid=VideoWriter('Movie_Camera_03.mp4','MPEG-4');
vid.FrameRate = 30;
vid.Quality = 90;

open(vid);
while (1)
    NewFile = strrep(Pattern, '<frame>',num2str(i));
    try
        I=double(imread(NewFile))/128;
    catch
        close(vid);
    end

    I(I>1.0)=1;

    writeVideo(vid,I);

    i = i+1;
    disp(i);
end
close(vid)




